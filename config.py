"""
Configuration file for Smart-Switch RAG project
"""

import os

# API Configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    print("WARNING: GEMINI_API_KEY not found in environment variables. Some features may not work.")

# Model Configuration
GEMINI_MODEL = "gemini-2.0-flash"
LOCAL_LLM_MODEL = "llava"  # For Ollama

# Database Configuration
# Use absolute path to work from any directory
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
CHROMA_DB_PATH = os.path.join(PROJECT_ROOT, "data", "chroma_clip_finetuned")  # Fine-tuned CLIP embeddings (77.3% Hit@5)
COLLECTION_NAME = "ai2d_finetuned"

# Data Processing Configuration
MAX_IMAGES_FOR_TESTING = 20  # Small dataset for testing
RATE_LIMIT_DELAY = 4  # Seconds between API calls
MAX_REQUESTS_PER_DAY = 1500

# Retrieval Configuration
TOP_K_RESULTS = 5

# Cross-Encoder Re-Ranking Configuration
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # Pre-trained cross-encoder for re-ranking
USE_RERANKING = True  # Enable two-stage retrieval with cross-encoder re-ranking
RERANK_TOP_K = 20  # Retrieve top-20 with CLIP, then re-rank to top-5

# Embedding Models
# Legacy: Text-only embeddings
SENTENCE_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Multi-modal: CLIP for both images and text
# Hard-mined CLIP model achieves 98.9% Hit@5 with reranking
CLIP_MODEL = os.path.join(PROJECT_ROOT, "data", "models", "clip-ai2d-hardmining")  # Hard-mined CLIP (98.9% Hit@5)
CLIP_MODEL_BEST = os.path.join(PROJECT_ROOT, "data", "models", "clip-ai2d-best")  # Previous best (94.8% Hit@5)
CLIP_MODEL_BASELINE = "openai/clip-vit-base-patch32"  # Original baseline (52.3% Hit@5)
USE_CLIP = True  # Set to True for scientific diagrams (AI2D)

# Active embedding model
EMBEDDING_MODEL = CLIP_MODEL if USE_CLIP else SENTENCE_EMBEDDING_MODEL

# Query Classification Keywords
HARD_QUERY_KEYWORDS = [
    "analyze", "compare", "explain", "summarize", 
    "what is the meaning", "describe in detail",
    "why", "how does", "relationship between",
    "difference between", "evaluate", "interpret"
]

# Question Type Patterns (for AI2D scientific diagrams)
QUESTION_PATTERNS = {
    "identification": [
        r"which (part|component|element|structure)",
        r"what is (the|this) (part|component|element)",
        r"identify the",
        r"point to the",
        r"label shows"
    ],
    "process": [
        r"how does",
        r"explain the process",
        r"describe how",
        r"what happens when",
        r"sequence of",
        r"steps? in"
    ],
    "definition": [
        r"what is",
        r"define",
        r"explain what",
        r"meaning of",
        r"purpose of"
    ],
    "comparison": [
        r"difference between",
        r"compare",
        r"contrast",
        r"similar to",
        r"distinguish between"
    ],
    "fill_blank": [
        r"_{2,}",  # Multiple underscores
        r"fill in",
        r"complete the",
        r"blank"
    ],
    "cause_effect": [
        r"why does",
        r"what causes",
        r"reason for",
        r"because",
        r"leads to"
    ]
}

# Prompts
QUERY_REFINEMENT_PROMPT = """You are an expert at reformulating user queries for optimal search retrieval.

Given the following user question, rewrite it into a clear, specific search query that will help retrieve the most relevant information from a knowledge base.

Rules:
1. Keep it concise but specific
2. Include key entities and concepts
3. Remove ambiguity
4. Focus on searchable terms

User Question: {query}

Refined Search Query:"""

# Answer Generation Prompts
SCIENTIFIC_RAG_PROMPT = """You are a knowledgeable science tutor explaining concepts using educational diagrams.

**Question:** {question}

**Retrieved Diagrams:**
{context}

**Instructions for your answer:**
1. Answer based ONLY on the information shown in the provided diagrams
2. Reference specific diagrams using [Diagram N] format (e.g., "As shown in [Diagram 1]...")
3. Explain step-by-step for educational clarity
4. If diagrams show processes, describe the sequence clearly
5. Use scientific terminology accurately
6. Include reasoning: explain WHY things work the way shown
7. If the provided diagrams don't contain enough information to fully answer, explicitly state what's missing
8. Structure your answer with clear paragraphs for readability

**Answer:**"""

COMPARISON_RAG_PROMPT = """You are a science educator helping students understand concepts by comparing multiple diagrams.

**Question:** {question}

**Diagram A:**
{diagram_a}

**Diagram B:**
{diagram_b}

**Instructions:**
1. First, describe what each diagram shows separately
2. Identify key similarities between the diagrams
3. Identify key differences
4. Explain how these similarities/differences relate to the question
5. Provide a clear, comprehensive answer
6. Cite diagrams using [Diagram A] and [Diagram B]

**Answer:**"""

METADATA_EXTRACTION_PROMPT = """**Role:** You are an expert AI assistant specialized in analyzing images and extracting structured metadata.

**Task:** Analyze the provided image and generate comprehensive metadata in JSON format.

**Output Format:** Return ONLY a valid JSON object with the following structure:
{{
    "caption": "A detailed description of the image (2-3 sentences)",
    "ocr_text": "Any visible text in the image (empty string if none)",
    "topics": ["topic1", "topic2", "topic3"],
    "objects": ["object1", "object2", "object3"],
    "scene_type": "indoor/outdoor/abstract/etc",
    "colors": ["dominant_color1", "dominant_color2"],
    "complexity": "simple/moderate/complex"
}}

**Important:** Ensure all fields are present. Extract information ONLY from what you can see in the image.
"""

# Scientific Diagram Metadata Extraction (for AI2D)
SCIENTIFIC_DIAGRAM_PROMPT = """**Role:** You are an expert science educator analyzing educational diagrams.

**Task:** Analyze this scientific diagram and extract detailed educational metadata in JSON format.

**Output Format:** Return ONLY a valid JSON object:
{{
    "caption": "Comprehensive description of what the diagram illustrates (3-4 sentences)",
    "diagram_type": "flow_chart/cycle/anatomy/process/comparison/hierarchy/other",
    "scientific_domain": "biology/chemistry/physics/earth_science/astronomy/other",
    "main_concept": "The primary scientific concept illustrated",
    "concepts": ["concept1", "concept2", "concept3"],
    "components": ["labeled_part1", "labeled_part2", "key_element1"],
    "relationships": ["relationship1: A causes B", "relationship2: X flows to Y"],
    "process_steps": ["step1", "step2", "step3"],
    "ocr_text": "All visible text, labels, and annotations",
    "educational_level": "elementary/middle_school/high_school/college",
    "question_types": ["definition/process/comparison/identification"],
    "topics": ["topic1", "topic2"],
    "objects": ["visual_element1", "visual_element2"],
    "scene_type": "diagram",
    "colors": ["color1", "color2"],
    "complexity": "simple/moderate/complex"
}}

**Focus on:**
1. Scientific accuracy of concepts
2. Relationships between diagram elements
3. Sequential processes if shown
4. All text labels and annotations
5. Educational context and difficulty level

**Important:** Extract ONLY information visible in the diagram.
"""

# UI Configuration
APP_TITLE = "Smart-Switch RAG System"
APP_DESCRIPTION = """
This intelligent RAG system uses:
- Smart Ingestion: Rich metadata extraction with Gemini
- Smart Retrieval: Query refinement for better results
- Smart Synthesis: Adaptive routing between local and cloud models
"""
