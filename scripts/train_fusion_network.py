"""
Train Adaptive Multi-Modal Fusion Network

This script trains a fusion network that learns optimal text/image weight combinations
for different types of queries. Uses retrieval performance as supervision signal.

Training strategy:
- Positive pairs: Queries that successfully retrieved correct diagram
- Negative pairs: Queries that failed OR retrieved incorrect diagrams
- Loss: Binary cross-entropy on fusion decision

Uses the best performing model: clip-ai2d-hardmining + cross-encoder reranking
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
from app.reranker import CrossEncoderReranker
from app.fusion_model import AdaptiveFusionNetwork, FusionTrainer, create_fusion_training_data
import config


def load_enhanced_data():
    """Load enhanced captions dataset"""
    data_path = parent_dir / "data" / "ai2d" / "ai2d_caption_enhanced.json"
    with open(data_path, 'r') as f:
        data = json.load(f)
    return data


def generate_embeddings(data, clip_embedder, image_dir):
    """
    Generate text and image embeddings for all diagrams.
    These will be used to create training pairs.
    """
    print("\nGenerating embeddings for fusion training...")
    
    text_embeddings = []
    image_embeddings = []
    valid_indices = []
    
    for idx, diagram in enumerate(tqdm(data, desc="Encoding diagrams")):
        img_path = image_dir / diagram['image']
        if not img_path.exists():
            continue
        
        try:
            # Encode text
            text_emb = clip_embedder.encode_text(diagram['caption'])
            
            # Encode image
            img = Image.open(img_path).convert('RGB')
            img_emb = clip_embedder.encode_image(img)
            
            text_embeddings.append(text_emb)
            image_embeddings.append(img_emb)
            valid_indices.append(idx)
            
        except Exception as e:
            print(f"Error processing {diagram['image']}: {e}")
            continue
    
    text_embeddings = np.array(text_embeddings)
    image_embeddings = np.array(image_embeddings)
    
    print(f"Generated embeddings for {len(valid_indices)} diagrams")
    print(f"Text embeddings: {text_embeddings.shape}")
    print(f"Image embeddings: {image_embeddings.shape}")
    
    return text_embeddings, image_embeddings, valid_indices


def create_training_pairs_from_embeddings(text_embeddings, image_embeddings, num_positives=2000, num_negatives=2000):
    """
    Create training pairs based on retrieval success/failure.
    
    Strategy:
    - Positive pairs: Query finds correct diagram in top-K
    - Negative pairs: Query fails to find correct diagram OR finds wrong diagram
    
    Args:
        text_embeddings: [N, D] text embeddings
        image_embeddings: [N, D] image embeddings
        num_positives: Number of positive training examples
        num_negatives: Number of negative training examples
    
    Returns:
        List of (text_emb, image_emb, label) tuples
    """
    print("\nCreating training pairs from embeddings...")
    
    N = len(text_embeddings)
    training_pairs = []
    
    # Normalize embeddings
    text_norm = text_embeddings / np.linalg.norm(text_embeddings, axis=1, keepdims=True)
    image_norm = image_embeddings / np.linalg.norm(image_embeddings, axis=1, keepdims=True)
    
    # Compute similarity matrix
    similarity = text_norm @ image_norm.T
    
    # Generate positive pairs (correct matches)
    print("Generating positive pairs...")
    positive_count = 0
    positive_indices = []
    
    for i in range(N):
        # Check if correct image (diagonal) is in top-K
        scores = similarity[i]
        ranked = np.argsort(-scores)
        
        # Position of correct answer
        correct_pos = np.where(ranked == i)[0][0]
        
        if correct_pos < 5:  # Success if in top-5
            positive_indices.append(i)
            positive_count += 1
            
            if positive_count >= num_positives:
                break
    
    # Sample from successful retrievals
    if len(positive_indices) > num_positives:
        positive_indices = np.random.choice(positive_indices, num_positives, replace=False)
    
    for i in positive_indices:
        training_pairs.append({
            'text_embedding': text_embeddings[i],
            'image_embedding': image_embeddings[i],
            'gt_embedding': image_embeddings[i],  # Ground truth is itself
            'label': 1.0  # Positive
        })
    
    print(f"Created {len(positive_indices)} positive pairs")
    
    # Generate negative pairs (failures or wrong matches)
    print("Generating negative pairs...")
    negative_count = 0
    
    # Strategy 1: Failed retrievals (correct answer not in top-K)
    for i in range(N):
        if i in positive_indices:
            continue
        
        scores = similarity[i]
        ranked = np.argsort(-scores)
        correct_pos = np.where(ranked == i)[0][0]
        
        if correct_pos >= 10:  # Failed to find in top-10
            training_pairs.append({
                'text_embedding': text_embeddings[i],
                'image_embedding': image_embeddings[i],
                'gt_embedding': image_embeddings[i],  # Ground truth is still itself
                'label': 0.0  # Negative (fusion failed)
            })
            negative_count += 1
            
            if negative_count >= num_negatives // 2:
                break
    
    # Strategy 2: Wrong matches (query with wrong image)
    while negative_count < num_negatives:
        i = np.random.randint(N)
        j = np.random.randint(N)
        
        if i == j:  # Skip correct pairs
            continue
        
        training_pairs.append({
            'text_embedding': text_embeddings[i],
            'image_embedding': image_embeddings[j],
            'gt_embedding': image_embeddings[i],  # Ground truth is still i
            'label': 0.0  # Negative (wrong match)
        })
        negative_count += 1
    
    print(f"Created {negative_count} negative pairs")
    print(f"Total training pairs: {len(training_pairs)}")
    
    # Shuffle
    np.random.shuffle(training_pairs)
    
    return training_pairs


def main():
    print("="*80)
    print("ADAPTIVE FUSION NETWORK TRAINING")
    print("="*80)
    
    # Configuration
    output_model_path = parent_dir / "data" / "models" / "fusion_network.pth"
    image_dir = parent_dir / "AI2D-Caption" / "ai2d_images"
    
    # Use best performing model
    best_clip_model = "data/models/clip-ai2d-hardmining"
    
    # Hyperparameters
    embed_dim = 512
    hidden_dim = 128
    num_epochs = 10
    batch_size = 64
    learning_rate = 1e-3
    
    # Device setup
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    
    print(f"\nConfiguration:")
    print(f"  CLIP Model: {best_clip_model} (hard-mined)")
    print(f"  Output: {output_model_path}")
    print(f"  Device: {device}")
    print(f"  Embed dim: {embed_dim}")
    print(f"  Hidden dim: {hidden_dim}")
    print(f"  Epochs: {num_epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Learning rate: {learning_rate}")
    
    # Load data
    print(f"\nLoading enhanced captions...")
    data = load_enhanced_data()
    print(f"Loaded {len(data)} diagrams")
    
    # Load hard-mined CLIP model
    print(f"\nLoading hard-mined CLIP model: {best_clip_model}")
    clip_embedder = CLIPEmbedder(
        model_name=best_clip_model,
        device=device
    )
    print("CLIP model loaded")
    
    # Generate embeddings
    text_embeddings, image_embeddings, valid_indices = generate_embeddings(
        data, clip_embedder, image_dir
    )
    
    # Create training pairs
    training_pairs = create_training_pairs_from_embeddings(
        text_embeddings,
        image_embeddings,
        num_positives=2000,
        num_negatives=2000
    )
    
    # Split into train/val
    split_idx = int(0.8 * len(training_pairs))
    train_pairs = training_pairs[:split_idx]
    val_pairs = training_pairs[split_idx:]
    
    print(f"\nData split:")
    print(f"  Train: {len(train_pairs)} pairs")
    print(f"  Val: {len(val_pairs)} pairs")
    
    # Create fusion network
    print(f"\nInitializing fusion network...")
    fusion_network = AdaptiveFusionNetwork(
        embed_dim=embed_dim,
        hidden_dim=hidden_dim
    ).to(device)
    
    print(f"Network parameters: {sum(p.numel() for p in fusion_network.parameters())}")
    
    # Create DataLoaders
    from torch.utils.data import TensorDataset, DataLoader
    
    # Convert training pairs to tensors
    train_text = torch.tensor(np.array([p['text_embedding'] for p in train_pairs]), dtype=torch.float32)
    train_image = torch.tensor(np.array([p['image_embedding'] for p in train_pairs]), dtype=torch.float32)
    train_gt = torch.tensor(np.array([p['gt_embedding'] for p in train_pairs]), dtype=torch.float32)
    train_labels = torch.tensor([p['label'] for p in train_pairs], dtype=torch.float32)
    
    val_text = torch.tensor(np.array([p['text_embedding'] for p in val_pairs]), dtype=torch.float32)
    val_image = torch.tensor(np.array([p['image_embedding'] for p in val_pairs]), dtype=torch.float32)
    val_gt = torch.tensor(np.array([p['gt_embedding'] for p in val_pairs]), dtype=torch.float32)
    val_labels = torch.tensor([p['label'] for p in val_pairs], dtype=torch.float32)
    
    train_dataset = TensorDataset(train_text, train_image, train_gt, train_labels)
    val_dataset = TensorDataset(val_text, val_image, val_gt, val_labels)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Create trainer
    trainer = FusionTrainer(
        model=fusion_network,
        learning_rate=learning_rate,
        device=device
    )
    
    # Train
    print(f"\n{'='*80}")
    print(f"Starting training...")
    print(f"{'='*80}\n")
    
    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=num_epochs,
        patience=3
    )
    
    # Save model
    print(f"\nSaving fusion network to: {output_model_path}")
    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'model_state_dict': fusion_network.state_dict(),
        'embed_dim': embed_dim,
        'hidden_dim': hidden_dim,
        'training_history': history
    }, output_model_path)
    
    print(f"\n{'='*80}")
    print(f"Training complete!")
    print(f"{'='*80}")
    print(f"Model saved to: {output_model_path}")
    print(f"Best validation loss: {min(history['val_loss']):.4f}")
    print(f"Best validation accuracy: {max(history['val_accuracy']):.3f}")
    print(f"Final train loss: {history['train_loss'][-1]:.4f}")
    print(f"\nNext steps:")
    print(f"1. Integrate fusion network into clip_utils.py")
    print(f"2. Update encode_multimodal() to use learned weights")
    print(f"3. Test in Streamlit app")


if __name__ == "__main__":
    main()
