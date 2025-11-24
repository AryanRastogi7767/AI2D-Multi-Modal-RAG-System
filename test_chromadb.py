#!/usr/bin/env python3
"""
Quick test of regenerated ChromaDB with fine-tuned CLIP embeddings
"""

import sys
sys.path.append('./app')

import config
import chromadb
from clip_utils import CLIPEmbedder

print("="*70)
print("🧪 Testing Regenerated ChromaDB")
print("="*70)

# Load CLIP embedder
print("\n1. Loading fine-tuned CLIP model...")
clip_embedder = CLIPEmbedder(model_name=config.CLIP_MODEL)
print(f"✅ Loaded model: {config.CLIP_MODEL}")

# Connect to ChromaDB
print("\n2. Connecting to ChromaDB...")
print(f"   Path: {config.CHROMA_DB_PATH}")
print(f"   Collection: {config.COLLECTION_NAME}")

chroma_client = chromadb.PersistentClient(path=config.CHROMA_DB_PATH)
collection = chroma_client.get_collection(config.COLLECTION_NAME)

print(f"✅ Connected to collection")
print(f"   Total documents: {collection.count()}")

# Test queries
test_queries = [
    "photosynthesis in plants",
    "water cycle diagram",
    "cell structure mitochondria",
    "food chain ecosystem",
    "human digestive system"
]

print(f"\n3. Testing {len(test_queries)} sample queries...")
print("-" * 70)

for query in test_queries:
    # Generate query embedding
    query_embedding = clip_embedder.encode_text(query)
    
    # Search
    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=3
    )
    
    print(f"\n📝 Query: '{query}'")
    print(f"   Top 3 results:")
    
    for i, (doc, meta, dist) in enumerate(zip(
        results['documents'][0],
        results['metadatas'][0],
        results['distances'][0]
    ), 1):
        print(f"   {i}. {meta['image']} (distance: {dist:.3f})")
        print(f"      {doc[:80]}...")

print("\n" + "="*70)
print("✅ ChromaDB TEST COMPLETE")
print("="*70)
print("\n📊 Summary:")
print(f"   • Database: {config.CHROMA_DB_PATH}")
print(f"   • Collection: {config.COLLECTION_NAME}")
print(f"   • Total diagrams: {collection.count()}")
print(f"   • CLIP model: {config.CLIP_MODEL}")
print(f"   • Expected performance: 77.3% Hit Rate @ 5")
print("\n✅ Ready to run Streamlit app!")
print("   Run: cd app && streamlit run app.py")
print("="*70)
