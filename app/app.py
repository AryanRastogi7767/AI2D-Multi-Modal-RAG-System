"""
Smart-Switch RAG: Main Streamlit Application
Phase 2-3: Local RAG App with Smart Query and Routing

Features:
- Text-based search: Ask questions about your images
- Image-based search: Upload an image to find visually similar content
- Multi-modal search: Combine text and image for precise results
- Smart query refinement with Gemini
- Smart routing between local and cloud models
"""

import os
import sys
import streamlit as st
from pathlib import Path
import chromadb
from PIL import Image
import matplotlib.pyplot as plt

# Add parent directory and app directory to path
parent_dir = Path(__file__).parent.parent.resolve()
app_dir = Path(__file__).parent.resolve()
if str(parent_dir) not in sys.path:
    sys.path.insert(0, str(parent_dir))
if str(app_dir) not in sys.path:
    sys.path.insert(0, str(app_dir))

import config
from utils import (
    initialize_gemini_client,
    classify_query_difficulty,
    refine_query_with_gemini,
    format_retrieved_context,
    generate_answer_with_gemini
)
from local_llm import generate_answer_with_ollama
from clip_utils import CLIPEmbedder
from question_classifier import QuestionClassifier
from reranker import CrossEncoderReranker


# Initialize cross-encoder re-ranker (lazy loaded)
@st.cache_resource
def load_reranker():
    """Load cross-encoder re-ranker with caching"""
    if config.USE_RERANKING:
        return CrossEncoderReranker()
    return None

# Page configuration
st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon="📖",
    layout="wide"
)


@st.cache_resource
def load_models():
    """Load CLIP embedder and ChromaDB"""
    try:
        # Load fine-tuned CLIP embedder (77.3% Hit Rate @ 5 on AI2D)
        clip_embedder = CLIPEmbedder(model_name=config.CLIP_MODEL)
        
        # Load ChromaDB
        chroma_client = chromadb.PersistentClient(path=config.CHROMA_DB_PATH)
        collection = chroma_client.get_collection(config.COLLECTION_NAME)
        
        # Initialize Gemini client (for metadata extraction and cloud synthesis)
        gemini_client = None
        if config.GEMINI_API_KEY:
            try:
                gemini_client = initialize_gemini_client()
            except:
                st.warning("⚠️ Gemini API key not configured. Some features will be limited.")
        
        # Initialize question classifier
        question_classifier = QuestionClassifier()
        
        return clip_embedder, collection, gemini_client, question_classifier
    
    except Exception as e:
        st.error(f"Error loading models: {e}")
        st.info("Make sure you've run the data ingestion notebook first!")
        return None, None, None, None


def retrieve_documents(collection, clip_embedder, query: str = None, image: Image.Image = None, top_k: int = 5, reranker=None):
    """
    Retrieve relevant documents from ChromaDB using CLIP multimodal embeddings.
    Optionally applies cross-encoder re-ranking for improved accuracy.
    
    Args:
        collection: ChromaDB collection
        clip_embedder: CLIPEmbedder instance
        query: Text query (optional)
        image: PIL Image for visual similarity search (optional)
        top_k: Number of results to return
        reranker: CrossEncoderReranker instance (optional)
    
    Returns:
        List of retrieved documents with metadata
    """
    # Determine retrieval count based on re-ranking
    retrieve_k = config.RERANK_TOP_K if (reranker and config.USE_RERANKING and query) else top_k
    
    # Generate query embedding based on input type
    if image is not None and query:
        # Multi-modal query: combine text and image embeddings
        # Note: text_weight=0.5 means 50% text, 50% visual (image_weight is 1 - text_weight)
        query_embedding = clip_embedder.encode_multimodal(
            text=query,
            image=image,
            text_weight=0.5  # Equal weight for user queries (50% text, 50% visual)
        )
    elif image is not None:
        # Image-only query: use CLIP visual encoder
        query_embedding = clip_embedder.encode_image(image)
    elif query:
        # Text-only query: use CLIP text encoder
        query_embedding = clip_embedder.encode_text(query)
    else:
        raise ValueError("Either query text or image must be provided")
    
    # Stage 1: CLIP retrieval
    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=retrieve_k
    )
    
    # Format results
    documents = []
    for i in range(len(results['documents'][0])):
        documents.append({
            'text': results['documents'][0][i],
            'metadata': results['metadatas'][0][i],
            'distance': results['distances'][0][i]
        })
    
    # Stage 2: Cross-encoder re-ranking (only for text queries)
    if reranker and config.USE_RERANKING and query and not image:
        documents = reranker.rerank(query, documents, top_k)
    else:
        documents = documents[:top_k]
    
    return documents


def show_explanation(clip_embedder, doc, query_text, idx):
    """Show visual and textual explanation for retrieval result"""
    st.markdown("---")
    st.markdown("### Explanation for This Result")
    
    # Get image path
    image_base_dir = parent_dir / "AI2D-Caption" / "ai2d_images"
    img_filename = doc['metadata'].get('image', '')
    
    if not img_filename:
        st.warning("Cannot generate explanation: image not available")
        return
    
    img_path = image_base_dir / img_filename
    
    if not img_path.exists():
        st.warning(f"Cannot generate explanation: image file not found at {img_path}")
        return
    
    try:
        # Load image
        image = Image.open(img_path)
        
        # Textual explanation
        caption = doc['metadata'].get('caption', '')
        clip_score = doc.get('clip_distance', doc.get('distance', 0))
        cross_encoder_score = doc.get('cross_encoder_score')
        
        explanation_text = clip_embedder.explain_retrieval(
            query=query_text,
            retrieved_caption=caption,
            clip_score=1.0 - clip_score,  # Convert distance to similarity
            cross_encoder_score=cross_encoder_score
        )
        
        st.markdown(explanation_text)
        
        # Visual attention explanation (only for text queries)
        if query_text:
            with st.spinner("Generating attention visualization..."):
                try:
                    fig = clip_embedder.visualize_attention(image, query_text)
                    st.pyplot(fig)
                    plt.close(fig)  # Close figure to prevent memory leaks
                    
                    # Top regions
                    top_regions = clip_embedder.get_top_matching_regions(image, query_text, top_k=3)
                    st.markdown("**Top 3 Most Relevant Image Regions:**")
                    for i, (row, col, score) in enumerate(top_regions, 1):
                        st.write(f"{i}. Region ({row}, {col}) - Attention Score: {score:.4f}")
                    
                except Exception as e:
                    st.warning(f"Could not generate attention visualization: {e}")
        
    except Exception as e:
        st.error(f"Error generating explanation: {e}")


def display_retrieved_documents(documents):
    """Display retrieved documents in the UI"""
    st.subheader("Retrieved Context")
    
    # Check if cross-encoder scores are available
    has_reranking = documents and 'cross_encoder_score' in documents[0]
    
    # Get the AI2D images directory
    image_base_dir = parent_dir / "AI2D-Caption" / "ai2d_images"
    
    for i, doc in enumerate(documents, 1):
        image_name = doc['metadata'].get('image', 'Unknown')
        
        # Build title with scores
        if has_reranking:
            title = f"Document {i} - {image_name} (CLIP: {doc.get('clip_distance', 0):.4f}, Cross-Encoder: {doc['cross_encoder_score']:.4f})"
        else:
            title = f"Document {i} - {image_name} (Distance: {doc['distance']:.4f})"
        
        with st.expander(title):
            col1, col2 = st.columns([1, 2])
            
            with col1:
                # Construct image path from metadata
                img_filename = doc['metadata'].get('image', '')
                
                if img_filename:
                    img_path = image_base_dir / img_filename
                    
                    if img_path.exists():
                        try:
                            image = Image.open(img_path)
                            st.image(image, use_container_width=True)
                        except Exception as e:
                            st.write(f"*Image not available: {e}*")
                    else:
                        st.write("*Image not found*")
                        st.write(f"*Path: {img_path}*")
                else:
                    st.write("*No image filename in metadata*")
            
            with col2:
                st.write("**Caption:**")
                caption = doc['metadata'].get('caption', 'N/A')
                st.write(caption[:300] + "..." if len(caption) > 300 else caption)
                
                # Objects and Topics are already comma-separated strings in ChromaDB
                objects = doc['metadata'].get('objects', 'N/A')
                st.write("**Objects:**", objects if objects else 'N/A')
                
                topics = doc['metadata'].get('topics', 'N/A')
                st.write("**Topics:**", topics if topics else 'N/A')
                
                ocr_text = doc['metadata'].get('ocr_text', '')
                if ocr_text:
                    st.write("**Text in Image:**", ocr_text)
                
                # Add explain button
                explain_key = f"explain_btn_{i}"
                if st.button("Explain This Result", key=explain_key):
                    st.session_state[f'show_explain_{i}'] = not st.session_state.get(f'show_explain_{i}', False)
                
                # Show explanation if toggled
                if st.session_state.get(f'show_explain_{i}', False):
                    # Need to pass clip_embedder and query from main context
                    if 'current_query' in st.session_state and 'clip_embedder' in st.session_state:
                        show_explanation(
                            st.session_state['clip_embedder'],
                            doc,
                            st.session_state['current_query'],
                            i
                        )


def main():
    # Header
    st.title(config.APP_TITLE)
    st.markdown(config.APP_DESCRIPTION)
    st.markdown("---")
    
    # Load models
    clip_embedder, collection, gemini_client, question_classifier = load_models()
    
    # Load cross-encoder reranker
    reranker = load_reranker() if config.USE_RERANKING else None
    
    if clip_embedder is None or collection is None:
        st.error("❌ Failed to load required models. Please check the setup.")
        return
    
    # Sidebar configuration
    with st.sidebar:
        st.header("Settings")
        
        # Feature toggles
        use_query_refinement = st.checkbox(
            "Smart Query Refinement",
            value=True,
            help="Use Gemini to refine queries for better retrieval",
            disabled=(gemini_client is None)
        )
        
        use_smart_routing = st.checkbox(
            "Smart-Switch Routing",
            value=True,
            help="Route complex queries to cloud model"
        )
        
        use_question_classification = st.checkbox(
            "Question Classification",
            value=True,
            help="Classify questions for optimized retrieval"
        )
        
        use_reranking = st.checkbox(
            "Cross-Encoder Re-Ranking",
            value=config.USE_RERANKING,
            help="Use cross-encoder for more accurate re-ranking (slower but better)"
        )
        
        top_k = st.slider("Number of documents to retrieve", 1, 10, config.TOP_K_RESULTS)
        
        show_debug = st.checkbox("Show Debug Info", value=False)
        
        st.markdown("---")
        st.info(f"Database: {collection.count()} documents")
        st.info(f"CLIP Model: {config.CLIP_MODEL}")
        if use_reranking and reranker:
            st.success("Cross-Encoder Re-Ranking: Enabled")
        elif config.USE_RERANKING:
            st.warning("Cross-Encoder: Loading...")
        st.info(f"Embedding dimension: {clip_embedder.get_embedding_dim()}")
    
    # Main query interface
    st.subheader("Search Your Knowledge Base")
    
    # Create tabs for different query modes
    tab1, tab2, tab3 = st.tabs(["Text Query", "Image Query", "Multi-Modal Query"])
    
    # Initialize session state for query inputs
    if 'query_text' not in st.session_state:
        st.session_state.query_text = ""
    if 'uploaded_image' not in st.session_state:
        st.session_state.uploaded_image = None
    
    # Tab 1: Text-only query
    with tab1:
        st.markdown("**Ask a question about your images:**")
        query_text = st.text_input(
            "Question:",
            placeholder="e.g., What objects are shown in outdoor scenes?",
            key="text_query_input",
            label_visibility="collapsed"
        )
        search_text = st.button("Search", type="primary", key="search_text")
        
        if search_text and query_text:
            st.session_state.query_text = query_text
            st.session_state.uploaded_image = None
            st.session_state.query_mode = "text"
    
    # Tab 2: Image-only query
    with tab2:
        st.markdown("**Upload an image to find similar images:**")
        uploaded_file = st.file_uploader(
            "Upload image",
            type=['png', 'jpg', 'jpeg', 'webp'],
            key="image_upload",
            label_visibility="collapsed"
        )
        
        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, caption="Query Image", width=300)
        
        search_image = st.button("Find Similar", type="primary", key="search_image")
        
        if search_image and uploaded_file:
            st.session_state.uploaded_image = Image.open(uploaded_file)
            st.session_state.query_text = ""
            st.session_state.query_mode = "image"
    
    # Tab 3: Multi-modal query
    with tab3:
        st.markdown("**Combine text and image for more precise results:**")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("**Text Description:**")
            multimodal_text = st.text_area(
                "Describe what you're looking for:",
                placeholder="e.g., Show me diagrams about solar systems",
                key="multimodal_text_input",
                label_visibility="collapsed"
            )
        
        with col2:
            st.markdown("**Reference Image:**")
            multimodal_file = st.file_uploader(
                "Upload reference image",
                type=['png', 'jpg', 'jpeg', 'webp'],
                key="multimodal_upload",
                label_visibility="collapsed"
            )
            
            if multimodal_file:
                multimodal_image = Image.open(multimodal_file)
                st.image(multimodal_image, caption="Reference Image", width=200)
        
        search_multimodal = st.button("Search with Both", type="primary", key="search_multimodal")
        
        if search_multimodal and (multimodal_text or multimodal_file):
            st.session_state.query_text = multimodal_text if multimodal_text else ""
            st.session_state.uploaded_image = Image.open(multimodal_file) if multimodal_file else None
            st.session_state.query_mode = "multimodal"
    
    # Process query if any search button was clicked
    if hasattr(st.session_state, 'query_mode'):
        query = st.session_state.query_text
        image_query = st.session_state.uploaded_image
        
        # Store for explainability
        st.session_state['current_query'] = query
        st.session_state['clip_embedder'] = clip_embedder
        
        if not query and not image_query:
            st.warning("Please provide either text, an image, or both.")
            return
        
        # Display query info
        st.markdown("---")
        if st.session_state.query_mode == "image":
            st.info("Query Mode: Image-based similarity search")
        elif st.session_state.query_mode == "multimodal":
            st.info("Query Mode: Multi-modal search (text + image)")
        else:
            st.info("Query Mode: Text-based search")
        
        with st.spinner("Processing your query..."):
            # Step 1: Question Classification (if enabled and text query)
            classification = None
            if query and use_question_classification:
                classification = question_classifier.classify(query)
                retrieval_strategy = question_classifier.get_retrieval_strategy(classification)
                
                if show_debug:
                    st.info(f"Question Type: **{classification['type']}**")
                    st.info(f"Difficulty: **{classification['difficulty']}**")
                    st.info(f"Keywords: {', '.join(classification['keywords'])}")
                
                # Adjust top_k based on strategy
                if retrieval_strategy['top_k'] != top_k:
                    top_k = retrieval_strategy['top_k']
                    if show_debug:
                        st.info(f"📈 Adjusted top_k to {top_k} based on question type")
            
            # Step 2: Classify query difficulty (fallback if classification disabled)
            difficulty = "EASY"
            if query:
                if classification:
                    difficulty = classification['difficulty']
                else:
                    difficulty = classify_query_difficulty(query)
                if show_debug and not classification:
                    st.info(f"Query Difficulty: **{difficulty}**")
            
            # Step 3: Query Refinement (if enabled and text query)
            refined_query = query
            if query and use_query_refinement and gemini_client:
                with st.spinner("Refining query..."):
                    refined_query = refine_query_with_gemini(query, gemini_client)
                    if show_debug:
                        st.success(f"Refined Query: *{refined_query}*")
            
            # Step 4: Retrieve documents (with CLIP multimodal support)
            with st.spinner("Retrieving relevant documents..."):
                documents = retrieve_documents(
                    collection,
                    clip_embedder,
                    query=refined_query if refined_query else None,
                    image=image_query,
                    top_k=top_k,
                    reranker=reranker if use_reranking else None
                )
            
            # Display retrieved documents
            display_retrieved_documents(documents)
            
            # Step 4: Smart-Switch Routing (only for text queries with answers)
            if query:  # Only generate answers for text queries
                st.markdown("---")
                
                if difficulty == "HARD" and use_smart_routing:
                    st.subheader("Smart-Switch: Complex Query Detected")
                    st.info("This appears to be a complex analytical question. Choose your preferred answer mode:")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        if st.button("Fast Local Answer", use_container_width=True):
                            st.session_state.answer_mode = "local"
                    
                    with col2:
                        if st.button("High-Quality Cloud Answer", use_container_width=True, disabled=(gemini_client is None)):
                            st.session_state.answer_mode = "cloud"
                    
                    # Generate answer based on selection
                    if hasattr(st.session_state, 'answer_mode'):
                        context = format_retrieved_context(documents)
                        
                        if st.session_state.answer_mode == "local":
                            with st.spinner("Generating answer with local model..."):
                                answer = generate_answer_with_ollama(query, context)
                                st.subheader("Answer (Local Model)")
                                st.write(answer)
                        
                        elif st.session_state.answer_mode == "cloud":
                            with st.spinner("Generating answer with Gemini..."):
                                answer = generate_answer_with_gemini(query, context, gemini_client)
                                st.subheader("Answer (Cloud Model)")
                                st.write(answer)
                
                else:
                    # Easy query - use local model
                    st.subheader("Answer")
                    context = format_retrieved_context(documents)
                    
                    with st.spinner("Generating answer..."):
                        answer = generate_answer_with_ollama(query, context)
                        st.write(answer)
            else:
                # Image-only search - just show similar images
                st.info("Image similarity search complete! Add a text query to get detailed answers about the images.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: gray;'>
        <small>Smart-Switch RAG System | Built with Streamlit, ChromaDB, and Gemini</small>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
