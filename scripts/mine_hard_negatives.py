"""
Hard Negative Mining for Contrastive Learning

This script mines hard negatives for CLIP fine-tuning by finding diagrams that are
visually or semantically similar but semantically incorrect. These challenging examples
help the model learn fine-grained distinctions.

Strategy:
1. Use current CLIP model to embed all training diagrams
2. For each diagram, find top-K most similar diagrams from different topics
3. These are "hard negatives" - confusingly similar but wrong
4. Save for use in training with contrastive loss
"""

import json
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from PIL import Image
import sys

# Add parent directory to path
parent_dir = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(parent_dir))

from app.clip_utils import CLIPEmbedder
import config


def load_training_data(data_path):
    """Load enhanced AI2D training data"""
    print(f"Loading training data from {data_path}...")
    with open(data_path, 'r') as f:
        data = json.load(f)
    print(f"Loaded {len(data)} diagrams")
    return data


def generate_all_embeddings(clip_model, data, image_dir):
    """Generate embeddings for all training diagrams"""
    print("\nGenerating embeddings for all diagrams...")
    
    embeddings = []
    valid_indices = []
    
    for idx, diagram in enumerate(tqdm(data)):
        img_path = image_dir / diagram['image']
        
        if not img_path.exists():
            continue
        
        try:
            # Load image
            image = Image.open(img_path).convert('RGB')
            
            # Generate multimodal embedding (image + caption)
            embedding = clip_model.encode_multimodal(
                text=diagram['caption'],
                image=image,
                text_weight=0.5  # Balanced fusion
            )
            
            embeddings.append(embedding)
            valid_indices.append(idx)
            
        except Exception as e:
            print(f"Error processing {diagram['image']}: {e}")
            continue
    
    embeddings = np.array(embeddings)
    print(f"\nGenerated {len(embeddings)} embeddings")
    
    return embeddings, valid_indices


def extract_topic(diagram):
    """
    Extract primary topic from diagram metadata.
    Since AI2D doesn't have explicit topics, we'll use:
    1. First 2-3 words of caption (domain indicator)
    2. Entities as semantic grouping
    """
    # Try explicit topics field first
    topics = diagram.get('topics', [])
    if topics and isinstance(topics, list) and len(topics) > 0:
        return topics[0]
    elif isinstance(topics, str) and topics:
        return topics.split(',')[0].strip()
    
    # Fallback: Use caption prefix (first significant words)
    caption = diagram.get('caption', '')
    if caption:
        # Extract first 3 words as topic proxy
        words = caption.lower().split()[:3]
        # Remove common articles/prepositions
        topic_words = [w for w in words if w not in {'the', 'this', 'a', 'an', 'in', 'on', 'of', 'for', 'to'}]
        if topic_words:
            return '_'.join(topic_words[:2])  # Use first 2 meaningful words
    
    # Last resort: Use entity types
    entities = diagram.get('entities', {})
    if entities and isinstance(entities, dict):
        # Get first entity label
        for entity_data in entities.values():
            if isinstance(entity_data, dict) and 'label' in entity_data:
                return entity_data['label'].lower()
    
    return 'unknown'


def mine_hard_negatives(embeddings, data, valid_indices, k=10, min_similarity=0.4):
    """
    Mine hard negatives for each training sample.
    
    Strategy:
    - Find top-K most similar diagrams (high similarity)
    - Filter to only keep cross-topic confusions (semantically incorrect)
    - Apply minimum similarity threshold to ensure they're actually hard
    - These are hard negatives: look similar but are wrong answers
    
    Args:
        embeddings: numpy array of shape (N, embedding_dim)
        data: list of diagram metadata
        valid_indices: indices of valid diagrams
        k: number of hard negatives per sample
        min_similarity: minimum cosine similarity to be considered "hard" (default: 0.4)
    
    Returns:
        Dictionary mapping index -> list of hard negative indices
    """
    print(f"\nMining top-{k} hard negatives for each diagram (min_similarity={min_similarity})...")
    
    # Normalize embeddings for cosine similarity
    embeddings_norm = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    
    # Compute similarity matrix (cosine similarity)
    similarity_matrix = embeddings_norm @ embeddings_norm.T
    
    hard_negatives = {}
    stats = {
        'total': 0, 
        'cross_topic': 0, 
        'same_topic': 0,
        'below_threshold': 0,
        'topic_distribution': {}
    }
    
    for i, data_idx in enumerate(tqdm(valid_indices)):
        diagram = data[data_idx]
        diagram_topic = extract_topic(diagram)
        
        # Track topic distribution
        stats['topic_distribution'][diagram_topic] = stats['topic_distribution'].get(diagram_topic, 0) + 1
        
        # Get similarities to all other diagrams
        similarities = similarity_matrix[i].copy()
        
        # Exclude self
        similarities[i] = -1
        
        # Apply minimum similarity threshold (filter out too-easy negatives)
        similarities[similarities < min_similarity] = -1
        
        # Get top-K most similar (potential hard negatives)
        top_k_indices = np.argsort(similarities)[-k*5:][::-1]  # Get 5x to account for filtering
        
        # Filter for cross-topic negatives (harder, more useful)
        cross_topic_negatives = []
        same_topic_negatives = []
        
        for j in top_k_indices:
            if j >= len(valid_indices):
                continue
            
            # Check if similarity meets threshold
            if similarities[j] < min_similarity:
                stats['below_threshold'] += 1
                continue
                
            neg_data_idx = valid_indices[j]
            neg_diagram = data[neg_data_idx]
            neg_topic = extract_topic(neg_diagram)
            
            if neg_topic != diagram_topic:
                cross_topic_negatives.append(neg_data_idx)
                stats['cross_topic'] += 1
            else:
                same_topic_negatives.append(neg_data_idx)
                stats['same_topic'] += 1
            
            # Stop when we have enough cross-topic negatives
            if len(cross_topic_negatives) >= k:
                break
        
        # Prioritize cross-topic, but allow same-topic as fallback
        hard_negatives_list = cross_topic_negatives[:k]
        if len(hard_negatives_list) < k:
            remaining = k - len(hard_negatives_list)
            hard_negatives_list.extend(same_topic_negatives[:remaining])
        
        hard_negatives[data_idx] = hard_negatives_list
        stats['total'] += len(hard_negatives_list)
    
    print(f"\nMining Statistics:")
    print(f"  Total hard negatives: {stats['total']}")
    print(f"  Cross-topic (preferred): {stats['cross_topic']}")
    print(f"  Same-topic (fallback): {stats['same_topic']}")
    print(f"  Below similarity threshold: {stats['below_threshold']}")
    print(f"  Average per diagram: {stats['total'] / len(hard_negatives):.1f}")
    print(f"\nTopic Distribution (top 10):")
    sorted_topics = sorted(stats['topic_distribution'].items(), key=lambda x: x[1], reverse=True)[:10]
    for topic, count in sorted_topics:
        print(f"  {topic}: {count}")
    
    return hard_negatives


def analyze_hard_negatives(hard_negatives, data, embeddings, valid_indices):
    """Analyze quality of mined hard negatives"""
    print("\nAnalyzing hard negative quality...")
    
    # Map valid_indices to embedding indices
    idx_to_emb = {data_idx: emb_idx for emb_idx, data_idx in enumerate(valid_indices)}
    
    similarities = []
    
    for data_idx, neg_list in list(hard_negatives.items())[:100]:  # Sample 100
        if data_idx not in idx_to_emb:
            continue
            
        emb_idx = idx_to_emb[data_idx]
        pos_emb = embeddings[emb_idx]
        
        for neg_data_idx in neg_list:
            if neg_data_idx in idx_to_emb:
                neg_emb_idx = idx_to_emb[neg_data_idx]
                neg_emb = embeddings[neg_emb_idx]
                
                # Compute similarity
                sim = np.dot(pos_emb, neg_emb) / (np.linalg.norm(pos_emb) * np.linalg.norm(neg_emb))
                similarities.append(sim)
    
    similarities = np.array(similarities)
    
    print(f"  Mean similarity: {similarities.mean():.3f}")
    print(f"  Std similarity: {similarities.std():.3f}")
    print(f"  Min similarity: {similarities.min():.3f}")
    print(f"  Max similarity: {similarities.max():.3f}")
    print(f"\n  Interpretation: Higher similarity = harder negatives (more challenging)")


def save_hard_negatives(hard_negatives, output_path):
    """Save hard negatives to JSON file"""
    print(f"\nSaving hard negatives to {output_path}...")
    
    # Convert to serializable format
    hard_negatives_serializable = {
        str(k): [int(v) for v in vals] 
        for k, vals in hard_negatives.items()
    }
    
    with open(output_path, 'w') as f:
        json.dump(hard_negatives_serializable, f, indent=2)
    
    print(f"Saved hard negatives for {len(hard_negatives)} diagrams")


def main():
    # Configuration
    data_path = parent_dir / "data" / "ai2d" / "ai2d_caption_enhanced.json"
    image_dir = parent_dir / "AI2D-Caption" / "ai2d_images"
    output_path = parent_dir / "data" / "ai2d" / "hard_negatives.json"
    k_negatives = 10  # Number of hard negatives per diagram
    
    print("="*60)
    print("Hard Negative Mining for Contrastive Learning")
    print("="*60)
    
    # Load CLIP model (use current fine-tuned model if available)
    print("\nLoading CLIP model...")
    try:
        clip_model = CLIPEmbedder(model_name=config.CLIP_MODEL)
        print(f"Using fine-tuned model: {config.CLIP_MODEL}")
    except:
        print("Fine-tuned model not found, using base CLIP")
        clip_model = CLIPEmbedder(model_name="openai/clip-vit-base-patch32")
    
    # Load training data
    data = load_training_data(data_path)
    
    # Generate embeddings
    embeddings, valid_indices = generate_all_embeddings(clip_model, data, image_dir)
    
    # Mine hard negatives
    hard_negatives = mine_hard_negatives(embeddings, data, valid_indices, k=k_negatives)
    
    # Analyze quality
    analyze_hard_negatives(hard_negatives, data, embeddings, valid_indices)
    
    # Save results
    save_hard_negatives(hard_negatives, output_path)
    
    print("\n" + "="*60)
    print("Hard negative mining complete!")
    print("="*60)
    print(f"\nNext steps:")
    print(f"1. Use these hard negatives in CLIP fine-tuning")
    print(f"2. Implement contrastive loss with hard negatives")
    print(f"3. Expected improvement: +2-3% on retrieval metrics")


if __name__ == "__main__":
    main()
