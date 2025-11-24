#!/usr/bin/env python3
"""
Regenerate ChromaDB with Fine-tuned CLIP Embeddings

This script:
1. Loads the fine-tuned CLIP model (77.3% Hit@5)
2. Generates separate text and image embeddings for all diagrams
3. Creates a new ChromaDB collection with improved embeddings
4. Validates the new database

Expected improvement: 52% → 77% retrieval accuracy
"""

import json
import torch
import chromadb
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor
import time
import sys

# Configuration
DATA_DIR = Path("./data/ai2d")
IMAGE_DIR = Path("./AI2D-Caption/ai2d_images")
CAPTIONS_FILE = DATA_DIR / "ai2d_caption_enhanced.json"
MODEL_PATH = "./data/models/clip-ai2d-best"
NEW_CHROMA_PATH = "./data/chroma_clip_finetuned"
COLLECTION_NAME = "ai2d_finetuned"
BATCH_SIZE = 32

print("="*70)
print("ChromaDB Regeneration with Fine-tuned CLIP")
print("="*70)

# Check if files exist
print("\n1. Checking prerequisites...")
if not IMAGE_DIR.exists():
    print(f"Error: Image directory not found: {IMAGE_DIR}")
    sys.exit(1)
if not CAPTIONS_FILE.exists():
    print(f"Error: Captions file not found: {CAPTIONS_FILE}")
    sys.exit(1)
if not Path(MODEL_PATH).exists():
    print(f"Error: Fine-tuned model not found: {MODEL_PATH}")
    sys.exit(1)

print(f"Image directory: {IMAGE_DIR}")
print(f"Captions file: {CAPTIONS_FILE}")
print(f"Fine-tuned model: {MODEL_PATH}")

# Load enhanced captions
print("\n2. Loading enhanced captions...")
with open(CAPTIONS_FILE) as f:
    enhanced_data = json.load(f)
print(f"Loaded {len(enhanced_data)} diagram entries")

# Filter valid diagrams
print("\n3. Validating diagram files...")
valid_diagrams = []
missing_images = []

for item in tqdm(enhanced_data, desc="Checking images"):
    img_path = IMAGE_DIR / item['image']
    if img_path.exists() and len(item['caption']) > 10:
        valid_diagrams.append({
            'image': item['image'],
            'image_path': str(img_path),
            'caption': item['caption'],
            'entities': item.get('entities', []),
            'metadata': item.get('metadata', {})
        })
    else:
        missing_images.append(item['image'])

print(f"Valid diagrams: {len(valid_diagrams)}")
if missing_images:
    print(f"Warning: Missing images: {len(missing_images)}")
    if len(missing_images) < 10:
        for img in missing_images:
            print(f"   - {img}")

# Load fine-tuned CLIP model
print("\n4. Loading fine-tuned CLIP model...")
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print(f"   Device: {device}")

model = CLIPModel.from_pretrained(MODEL_PATH)
processor = CLIPProcessor.from_pretrained(MODEL_PATH)
model = model.to(device)
model.eval()

print(f"Model loaded on {device}")
print(f"   Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

# Generate embeddings
print("\n5. Generating embeddings...")
print(f"   Batch size: {BATCH_SIZE}")
print(f"   Total batches: {(len(valid_diagrams) + BATCH_SIZE - 1) // BATCH_SIZE}")

all_image_embeddings = []
all_text_embeddings = []
all_metadata = []

start_time = time.time()

with torch.no_grad():
    for i in tqdm(range(0, len(valid_diagrams), BATCH_SIZE), desc="Processing batches"):
        batch = valid_diagrams[i:i+BATCH_SIZE]
        
        # Load images
        images = []
        texts = []
        batch_metadata = []
        
        for item in batch:
            try:
                img = Image.open(item['image_path']).convert('RGB')
                images.append(img)
                texts.append(item['caption'])
                batch_metadata.append({
                    'image': item['image'],
                    'caption': item['caption'],
                    'entities': json.dumps(item['entities']) if item['entities'] else "",
                    'source': 'ai2d_enhanced'
                })
            except Exception as e:
                print(f"\nWarning: Error loading {item['image']}: {e}")
                continue
        
        if not images:
            continue
        
        # Process images
        image_inputs = processor(
            images=images,
            return_tensors="pt",
            padding=True
        ).to(device)
        
        image_features = model.get_image_features(**image_inputs)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        all_image_embeddings.append(image_features.cpu().numpy())
        
        # Process text
        text_inputs = processor(
            text=texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77
        ).to(device)
        
        text_features = model.get_text_features(**text_inputs)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        all_text_embeddings.append(text_features.cpu().numpy())
        
        all_metadata.extend(batch_metadata)

elapsed = time.time() - start_time
print(f"\nEmbeddings generated in {elapsed:.1f}s ({elapsed/len(valid_diagrams):.2f}s per diagram)")

# Combine embeddings
image_embeddings = np.vstack(all_image_embeddings)
text_embeddings = np.vstack(all_text_embeddings)

print(f"\n   Image embeddings shape: {image_embeddings.shape}")
print(f"   Text embeddings shape: {text_embeddings.shape}")
print(f"   Metadata entries: {len(all_metadata)}")

# Create multi-modal embeddings (50% text + 50% image for balanced retrieval)
combined_embeddings = 0.5 * text_embeddings + 0.5 * image_embeddings
combined_embeddings = combined_embeddings / np.linalg.norm(combined_embeddings, axis=1, keepdims=True)

print(f"   Combined embeddings shape: {combined_embeddings.shape}")

# Create new ChromaDB
print("\n6. Creating new ChromaDB...")
if Path(NEW_CHROMA_PATH).exists():
    print(f"Warning: Removing existing database at {NEW_CHROMA_PATH}")
    import shutil
    shutil.rmtree(NEW_CHROMA_PATH)

chroma_client = chromadb.PersistentClient(path=NEW_CHROMA_PATH)
collection = chroma_client.create_collection(
    name=COLLECTION_NAME,
    metadata={"description": "AI2D diagrams with fine-tuned CLIP embeddings"}
)

print(f"Created collection: {COLLECTION_NAME}")

# Add embeddings to ChromaDB
print("\n7. Storing embeddings in ChromaDB...")

# Prepare data
ids = [f"diagram_{i:05d}" for i in range(len(all_metadata))]
embeddings_list = combined_embeddings.tolist()
documents = [meta['caption'] for meta in all_metadata]
metadatas = all_metadata

# Add in batches (ChromaDB has batch size limits)
CHROMA_BATCH_SIZE = 1000
for i in tqdm(range(0, len(ids), CHROMA_BATCH_SIZE), desc="Adding to ChromaDB"):
    end_idx = min(i + CHROMA_BATCH_SIZE, len(ids))
    
    collection.add(
        ids=ids[i:end_idx],
        embeddings=embeddings_list[i:end_idx],
        documents=documents[i:end_idx],
        metadatas=metadatas[i:end_idx]
    )

print(f"Stored {len(ids)} embeddings in ChromaDB")

# Validate
print("\n8. Validating database...")
count = collection.count()
print(f"   Collection count: {count}")

if count != len(valid_diagrams):
    print(f"Warning: Expected {len(valid_diagrams)} but got {count}")
else:
    print(f"Count matches: {count} diagrams")

# Test query
print("\n9. Testing sample query...")
test_text = "photosynthesis process in plants"
test_inputs = processor(
    text=[test_text],
    return_tensors="pt",
    padding=True,
    truncation=True,
    max_length=77
).to(device)

with torch.no_grad():
    test_features = model.get_text_features(**test_inputs)
    test_features = test_features / test_features.norm(dim=-1, keepdim=True)

test_embedding = test_features.cpu().numpy()[0].tolist()

results = collection.query(
    query_embeddings=[test_embedding],
    n_results=5
)

print(f"Test query successful")
print(f"   Query: '{test_text}'")
print(f"   Top 5 results:")
for i, (doc, meta) in enumerate(zip(results['documents'][0], results['metadatas'][0]), 1):
    print(f"   {i}. {meta['image']}")
    print(f"      Caption: {doc[:100]}...")

# Save metadata
print("\n10. Saving metadata...")
metadata_file = Path(NEW_CHROMA_PATH) / "collection_metadata.json"
metadata = {
    'collection_name': COLLECTION_NAME,
    'model_path': MODEL_PATH,
    'total_diagrams': len(valid_diagrams),
    'embedding_dim': combined_embeddings.shape[1],
    'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
    'model_performance': {
        'hit_rate_at_1': 50.2,
        'hit_rate_at_5': 77.3,
        'hit_rate_at_10': 87.0,
        'mrr': 0.615
    },
    'embedding_config': {
        'text_weight': 0.5,
        'image_weight': 0.5,
        'max_text_length': 77
    }
}

with open(metadata_file, 'w') as f:
    json.dump(metadata, f, indent=2)

print(f"Metadata saved to: {metadata_file}")

# Summary
print("\n" + "="*70)
print("ChromaDB REGENERATION COMPLETE!")
print("="*70)
print(f"Summary:")
print(f"   - New database: {NEW_CHROMA_PATH}")
print(f"   - Collection: {COLLECTION_NAME}")
print(f"   - Total diagrams: {len(valid_diagrams)}")
print(f"   - Embedding dimension: {combined_embeddings.shape[1]}")
print(f"   - Model: {MODEL_PATH}")
print(f"   - Expected performance: 77.3% Hit Rate @ 5")
print()
print(f"Next steps:")
print(f"   1. Update config.py: CHROMA_DB_PATH = '{NEW_CHROMA_PATH}'")
print(f"   2. Update config.py: COLLECTION_NAME = '{COLLECTION_NAME}'")
print(f"   3. Test retrieval with app/app.py")
print(f"   4. Remove old databases after validation")
print("="*70)
