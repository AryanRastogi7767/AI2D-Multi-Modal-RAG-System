"""
CLIP Fine-Tuning with Hard Negative Mining

This script fine-tunes the existing CLIP model using hard negatives mined from
the training data. Uses contrastive loss with hard negatives to improve fine-grained
discrimination.

Expected improvement: +2-3% on retrieval metrics (77.3% → 79-80% Hit@5)

Model will be saved as: data/models/clip-ai2d-hardmining/
"""

import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from tqdm import tqdm
from PIL import Image
import numpy as np
import sys
from datetime import datetime

# Add parent directory to path
parent_dir = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(parent_dir))

from transformers import CLIPModel, CLIPProcessor
import config


class HardNegativeDataset(Dataset):
    """
    Dataset that provides positive pairs and hard negative pairs for contrastive learning.
    """
    
    def __init__(self, data, hard_negatives, full_data, image_dir, processor, use_hard_negatives=True):
        """
        Args:
            data: List of diagram dictionaries (subset for train/val)
            hard_negatives: Dict mapping index -> list of hard negative indices (refers to full_data)
            full_data: Complete list of all diagrams (needed to look up hard negatives)
            image_dir: Path to image directory
            processor: CLIP processor
            use_hard_negatives: If True, use hard negatives; else use random negatives
        """
        self.data = data
        self.full_data = full_data
        self.hard_negatives = hard_negatives
        self.image_dir = Path(image_dir)
        self.processor = processor
        self.use_hard_negatives = use_hard_negatives
        
        # Create mapping from diagram image filename to its index in data
        self.image_to_idx = {diagram['image']: idx for idx, diagram in enumerate(data)}
        
        # Filter to only diagrams that have hard negatives and valid images
        self.valid_indices = []
        for idx, diagram in enumerate(data):
            img_path = self.image_dir / diagram['image']
            if img_path.exists():
                self.valid_indices.append(idx)
        
        print(f"Dataset size: {len(self.valid_indices)} valid diagrams")
    
    def __len__(self):
        return len(self.valid_indices)
    
    def __getitem__(self, idx):
        data_idx = self.valid_indices[idx]
        pos_diagram = self.data[data_idx]
        
        # Load positive image and caption
        pos_img_path = self.image_dir / pos_diagram['image']
        pos_image = Image.open(pos_img_path).convert('RGB')
        pos_caption = pos_diagram['caption']
        
        # Find original index in full dataset
        pos_image_name = pos_diagram['image']
        original_idx = None
        for i, diagram in enumerate(self.full_data):
            if diagram['image'] == pos_image_name:
                original_idx = i
                break
        
        # Get hard negative
        neg_diagram = None
        if self.use_hard_negatives and original_idx is not None:
            neg_indices = self.hard_negatives.get(str(original_idx), [])
            
            # Try to find a hard negative that exists in our subset
            attempts = 0
            while attempts < 10 and neg_diagram is None:
                if neg_indices:
                    neg_full_idx = np.random.choice(neg_indices)
                    neg_image_name = self.full_data[neg_full_idx]['image']
                    
                    # Check if this negative is in our current subset
                    if neg_image_name in self.image_to_idx:
                        neg_subset_idx = self.image_to_idx[neg_image_name]
                        neg_diagram = self.data[neg_subset_idx]
                        break
                attempts += 1
        
        # Fallback to random negative from current subset if no hard negative found
        if neg_diagram is None:
            neg_idx = np.random.choice(len(self.data))
            while neg_idx == data_idx:
                neg_idx = np.random.choice(len(self.data))
            neg_diagram = self.data[neg_idx]
        
        # Load negative image and caption
        neg_img_path = self.image_dir / neg_diagram['image']
        if neg_img_path.exists():
            neg_image = Image.open(neg_img_path).convert('RGB')
            neg_caption = neg_diagram['caption']
        else:
            # Fallback to positive if negative image not found
            neg_image = pos_image
            neg_caption = pos_caption
        
        # Process inputs
        pos_inputs = self.processor(
            text=[pos_caption],
            images=pos_image,
            return_tensors="pt",
            padding='max_length',
            truncation=True,
            max_length=77
        )
        
        neg_inputs = self.processor(
            text=[neg_caption],
            images=neg_image,
            return_tensors="pt",
            padding='max_length',
            truncation=True,
            max_length=77
        )
        
        return {
            'pos_pixel_values': pos_inputs['pixel_values'].squeeze(0),
            'pos_input_ids': pos_inputs['input_ids'].squeeze(0),
            'pos_attention_mask': pos_inputs['attention_mask'].squeeze(0),
            'neg_pixel_values': neg_inputs['pixel_values'].squeeze(0),
            'neg_input_ids': neg_inputs['input_ids'].squeeze(0),
            'neg_attention_mask': neg_inputs['attention_mask'].squeeze(0),
        }


def contrastive_loss_with_hard_negatives(
    pos_image_embeds,
    pos_text_embeds,
    neg_image_embeds,
    neg_text_embeds,
    temperature=0.07,
    hard_negative_weight=1.5
):
    """
    Modified InfoNCE loss that emphasizes hard negatives.
    
    Args:
        pos_image_embeds: Image embeddings for positive pairs [batch_size, embed_dim]
        pos_text_embeds: Text embeddings for positive pairs [batch_size, embed_dim]
        neg_image_embeds: Image embeddings for hard negatives [batch_size, embed_dim]
        neg_text_embeds: Text embeddings for hard negatives [batch_size, embed_dim]
        temperature: Temperature parameter for contrastive loss
        hard_negative_weight: Weight multiplier for hard negative similarity
    
    Returns:
        Contrastive loss value
    """
    batch_size = pos_image_embeds.shape[0]
    
    # Normalize embeddings - use contiguous() to ensure proper memory layout
    pos_image_embeds = F.normalize(pos_image_embeds, dim=-1).contiguous()
    pos_text_embeds = F.normalize(pos_text_embeds, dim=-1).contiguous()
    neg_image_embeds = F.normalize(neg_image_embeds, dim=-1).contiguous()
    neg_text_embeds = F.normalize(neg_text_embeds, dim=-1).contiguous()
    
    # Compute similarity matrix: image vs all text (positive + negative)
    # Shape: [batch_size, 2*batch_size]
    all_text_embeds = torch.cat([pos_text_embeds, neg_text_embeds], dim=0)
    logits = torch.mm(pos_image_embeds, all_text_embeds.T) / temperature
    
    # Apply hard negative weighting to the second half of logits
    # First batch_size columns are positives and in-batch negatives
    # Second batch_size columns are hard negatives
    logits[:, batch_size:] = logits[:, batch_size:] * hard_negative_weight
    
    # Labels: diagonal elements are correct (position i matches text i)
    labels = torch.arange(batch_size, dtype=torch.long, device=logits.device)
    
    # Cross-entropy loss
    loss = F.cross_entropy(logits, labels)
    
    return loss


def train_one_epoch(model, train_loader, optimizer, device, epoch):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    num_batches = 0
    
    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}")
    
    for batch in progress_bar:
        # Move to device
        pos_pixel_values = batch['pos_pixel_values'].to(device)
        pos_input_ids = batch['pos_input_ids'].to(device)
        pos_attention_mask = batch['pos_attention_mask'].to(device)
        neg_pixel_values = batch['neg_pixel_values'].to(device)
        neg_input_ids = batch['neg_input_ids'].to(device)
        neg_attention_mask = batch['neg_attention_mask'].to(device)
        
        # Forward pass - positive pairs
        # Clone and detach to ensure contiguous memory
        pos_image_embeds = model.get_image_features(pixel_values=pos_pixel_values).clone()
        pos_text_embeds = model.get_text_features(
            input_ids=pos_input_ids,
            attention_mask=pos_attention_mask
        ).clone()
        
        # Forward pass - negative pairs
        neg_image_embeds = model.get_image_features(pixel_values=neg_pixel_values).clone()
        neg_text_embeds = model.get_text_features(
            input_ids=neg_input_ids,
            attention_mask=neg_attention_mask
        ).clone()
        
        # Compute loss with hard negatives
        loss = contrastive_loss_with_hard_negatives(
            pos_image_embeds,
            pos_text_embeds,
            neg_image_embeds,
            neg_text_embeds
        )
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Update metrics
        total_loss += loss.item()
        num_batches += 1
        
        # Update progress bar
        progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    avg_loss = total_loss / num_batches
    return avg_loss


def evaluate(model, val_loader, device):
    """Evaluate model on validation set"""
    model.eval()
    total_loss = 0
    num_batches = 0
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Evaluating"):
            # Move to device
            pos_pixel_values = batch['pos_pixel_values'].to(device)
            pos_input_ids = batch['pos_input_ids'].to(device)
            pos_attention_mask = batch['pos_attention_mask'].to(device)
            neg_pixel_values = batch['neg_pixel_values'].to(device)
            neg_input_ids = batch['neg_input_ids'].to(device)
            neg_attention_mask = batch['neg_attention_mask'].to(device)
            
            # Forward pass - positive pairs
            pos_image_embeds = model.get_image_features(pixel_values=pos_pixel_values).clone()
            pos_text_embeds = model.get_text_features(
                input_ids=pos_input_ids,
                attention_mask=pos_attention_mask
            ).clone()
            
            # Forward pass - negative pairs
            neg_image_embeds = model.get_image_features(pixel_values=neg_pixel_values).clone()
            neg_text_embeds = model.get_text_features(
                input_ids=neg_input_ids,
                attention_mask=neg_attention_mask
            ).clone()
            
            # Compute loss
            loss = contrastive_loss_with_hard_negatives(
                pos_image_embeds,
                pos_text_embeds,
                neg_image_embeds,
                neg_text_embeds
            )
            
            total_loss += loss.item()
            num_batches += 1
    
    avg_loss = total_loss / num_batches
    return avg_loss


def main():
    print("="*60)
    print("CLIP Fine-Tuning with Hard Negative Mining")
    print("="*60)
    
    # Configuration
    base_model_path = parent_dir / "data" / "models" / "clip-ai2d-best"
    output_model_path = parent_dir / "data" / "models" / "clip-ai2d-hardmining"
    data_path = parent_dir / "data" / "ai2d" / "ai2d_caption_enhanced.json"
    hard_negatives_path = parent_dir / "data" / "ai2d" / "hard_negatives.json"
    image_dir = parent_dir / "AI2D-Caption" / "ai2d_images"
    
    # Hyperparameters
    batch_size = 16
    learning_rate = 5e-6  # Lower than initial training
    num_epochs = 3
    patience = 2
    train_split = 0.8
    
    # Device setup
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    
    print(f"\nConfiguration:")
    print(f"  Base model: {base_model_path}")
    print(f"  Output model: {output_model_path}")
    print(f"  Device: {device}")
    print(f"  Batch size: {batch_size}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Epochs: {num_epochs}")
    print(f"  Patience: {patience}")
    
    # Load data
    print(f"\nLoading data...")
    with open(data_path, 'r') as f:
        data = json.load(f)
    print(f"Loaded {len(data)} diagrams")
    
    # Load hard negatives
    print(f"Loading hard negatives...")
    with open(hard_negatives_path, 'r') as f:
        hard_negatives = json.load(f)
    print(f"Loaded hard negatives for {len(hard_negatives)} diagrams")
    
    # Load model and processor
    print(f"\nLoading base CLIP model: {base_model_path}")
    model = CLIPModel.from_pretrained(str(base_model_path))
    processor = CLIPProcessor.from_pretrained(str(base_model_path))
    model.to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    
    # Split data
    train_size = int(len(data) * train_split)
    train_data = data[:train_size]
    val_data = data[train_size:]
    
    print(f"\nData split:")
    print(f"  Train: {len(train_data)} diagrams")
    print(f"  Val: {len(val_data)} diagrams")
    
    # Create datasets
    print(f"\nCreating datasets...")
    train_dataset = HardNegativeDataset(
        train_data, 
        hard_negatives, 
        data,  # Pass full data for hard negative lookup
        image_dir, 
        processor,
        use_hard_negatives=True
    )
    
    val_dataset = HardNegativeDataset(
        val_data,
        hard_negatives,
        data,  # Pass full data for hard negative lookup
        image_dir,
        processor,
        use_hard_negatives=True
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=(device == "cuda")
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=(device == "cuda")
    )
    
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    
    # Training loop
    print(f"\n{'='*60}")
    print(f"Starting training with hard negatives...")
    print(f"{'='*60}\n")
    
    best_val_loss = float('inf')
    patience_counter = 0
    training_history = []
    
    for epoch in range(1, num_epochs + 1):
        print(f"\nEpoch {epoch}/{num_epochs}")
        print("-" * 60)
        
        # Train
        train_loss = train_one_epoch(model, train_loader, optimizer, device, epoch)
        
        # Evaluate
        val_loss = evaluate(model, val_loader, device)
        
        # Log results
        print(f"\nEpoch {epoch} Results:")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss:   {val_loss:.4f}")
        
        training_history.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'timestamp': datetime.now().isoformat()
        })
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            
            # Save checkpoint
            output_model_path.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(output_model_path)
            processor.save_pretrained(output_model_path)
            
            print(f"  [SAVED] New best model! (val_loss: {val_loss:.4f})")
        else:
            patience_counter += 1
            print(f"  [WARNING] No improvement (patience: {patience_counter}/{patience})")
            
            if patience_counter >= patience:
                print(f"\n[STOP] Early stopping triggered!")
                break
    
    # Save training history
    history_path = output_model_path / "training_history.json"
    with open(history_path, 'w') as f:
        json.dump(training_history, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Training complete!")
    print(f"{'='*60}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Model saved to: {output_model_path}")
    print(f"Training history saved to: {history_path}")
    
    print(f"\nNext steps:")
    print(f"1. Evaluate new model with: python evaluate_reranking.py")
    print(f"2. Compare performance: clip-ai2d-best (77.3%) vs clip-ai2d-hardmining (expected ~79-80%)")
    print(f"3. Update config.py to use new model if performance improves")


if __name__ == "__main__":
    main()
