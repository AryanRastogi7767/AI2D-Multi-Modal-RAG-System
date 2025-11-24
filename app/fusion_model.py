"""
Adaptive Multi-Modal Fusion Network

This module learns optimal weights for combining text and image embeddings
instead of using fixed 50/50 split. Different queries benefit from different
text/image balance.

Architecture:
- Input: Concatenated text + image embeddings
- MLP: Learns query-adaptive fusion weights
- Output: Fused embedding with learned weights

Expected Benefits:
- Better handling of text-heavy queries (e.g., "describe the process of...")
- Better handling of image-heavy queries (e.g., "find similar structure")
- Improved overall retrieval accuracy
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple
import numpy as np


class AdaptiveFusionNetwork(nn.Module):
    """
    Neural network that learns optimal fusion weights for text and image embeddings.
    
    Given text and image embeddings, predicts weights alpha and beta such that:
        fused_embedding = alpha * text_embed + beta * image_embed
        where alpha + beta = 1 (via softmax)
    """
    
    def __init__(self, embed_dim: int = 512, hidden_dim: int = 128, dropout: float = 0.1):
        """
        Initialize fusion network.
        
        Args:
            embed_dim: Dimension of CLIP embeddings (512 for ViT-B/32)
            hidden_dim: Hidden layer dimension
            dropout: Dropout rate for regularization
        """
        super().__init__()
        
        self.embed_dim = embed_dim
        
        # MLP to predict fusion weights
        self.fusion_mlp = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden_dim),  # Concatenated input
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2),  # Output: [weight_text, weight_image]
            nn.Softmax(dim=-1)  # Ensure weights sum to 1
        )
    
    def forward(
        self, 
        text_embed: torch.Tensor, 
        image_embed: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass: compute adaptive fusion.
        
        Args:
            text_embed: Text embeddings [batch_size, embed_dim]
            image_embed: Image embeddings [batch_size, embed_dim]
        
        Returns:
            fused_embed: Fused embeddings [batch_size, embed_dim]
            weights: Fusion weights [batch_size, 2] (text_weight, image_weight)
        """
        # Concatenate embeddings
        combined = torch.cat([text_embed, image_embed], dim=-1)
        
        # Predict weights
        weights = self.fusion_mlp(combined)  # [batch_size, 2]
        
        # Apply weights
        text_weight = weights[:, 0:1]  # [batch_size, 1]
        image_weight = weights[:, 1:2]  # [batch_size, 1]
        
        fused = text_weight * text_embed + image_weight * image_embed
        
        # L2 normalize (important for retrieval)
        fused = F.normalize(fused, p=2, dim=-1)
        
        return fused, weights
    
    def get_weight_stats(self, weights: torch.Tensor) -> dict:
        """
        Compute statistics about learned weights.
        
        Args:
            weights: Fusion weights [batch_size, 2]
        
        Returns:
            Dictionary with weight statistics
        """
        text_weights = weights[:, 0].cpu().numpy()
        image_weights = weights[:, 1].cpu().numpy()
        
        return {
            'text_mean': float(text_weights.mean()),
            'text_std': float(text_weights.std()),
            'image_mean': float(image_weights.mean()),
            'image_std': float(image_weights.std()),
            'text_max': float(text_weights.max()),
            'text_min': float(text_weights.min())
        }


class FusionTrainer:
    """Trainer for adaptive fusion network"""
    
    def __init__(
        self,
        model: AdaptiveFusionNetwork,
        learning_rate: float = 1e-4,
        device: str = 'cuda'
    ):
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        self.criterion = nn.BCEWithLogitsLoss()
    
    def train_step(
        self,
        text_embeds: torch.Tensor,
        image_embeds: torch.Tensor,
        gt_embeds: torch.Tensor,
        labels: torch.Tensor
    ) -> float:
        """
        Single training step.
        
        Args:
            text_embeds: Query text embeddings [batch_size, embed_dim]
            image_embeds: Retrieved image embeddings [batch_size, embed_dim]
            gt_embeds: Ground truth diagram embeddings [batch_size, embed_dim]
            labels: 1 if correct match, 0 if negative [batch_size]
        
        Returns:
            Loss value
        """
        self.model.train()
        self.optimizer.zero_grad()
        
        # Move to device
        text_embeds = text_embeds.to(self.device)
        image_embeds = image_embeds.to(self.device)
        gt_embeds = gt_embeds.to(self.device)
        labels = labels.to(self.device)
        
        # Forward pass: get fused embeddings
        fused_embeds, weights = self.model(text_embeds, image_embeds)
        
        # Compute similarity with ground truth
        similarities = (fused_embeds * gt_embeds).sum(dim=-1)  # Cosine similarity
        
        # Binary classification loss
        loss = self.criterion(similarities, labels.float())
        
        # Backward pass
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def evaluate(
        self,
        text_embeds: torch.Tensor,
        image_embeds: torch.Tensor,
        gt_embeds: torch.Tensor,
        labels: torch.Tensor
    ) -> dict:
        """
        Evaluation step.
        
        Returns:
            Dictionary with metrics
        """
        self.model.eval()
        
        with torch.no_grad():
            text_embeds = text_embeds.to(self.device)
            image_embeds = image_embeds.to(self.device)
            gt_embeds = gt_embeds.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            fused_embeds, weights = self.model(text_embeds, image_embeds)
            
            # Compute similarity
            similarities = (fused_embeds * gt_embeds).sum(dim=-1)
            
            # Loss
            loss = self.criterion(similarities, labels.float())
            
            # Accuracy (threshold at 0.5)
            predictions = (torch.sigmoid(similarities) > 0.5).float()
            accuracy = (predictions == labels).float().mean()
            
            # Weight statistics
            weight_stats = self.model.get_weight_stats(weights)
        
        return {
            'loss': loss.item(),
            'accuracy': accuracy.item(),
            **weight_stats
        }
    
    def train(
        self,
        train_loader,
        val_loader,
        num_epochs: int = 10,
        patience: int = 3
    ) -> dict:
        """
        Full training loop with validation and early stopping.
        
        Args:
            train_loader: DataLoader for training data
            val_loader: DataLoader for validation data
            num_epochs: Maximum number of epochs
            patience: Early stopping patience
        
        Returns:
            Training history dictionary
        """
        from tqdm import tqdm
        
        history = {
            'train_loss': [],
            'val_loss': [],
            'val_accuracy': []
        }
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(1, num_epochs + 1):
            print(f"\nEpoch {epoch}/{num_epochs}")
            print("-" * 60)
            
            # Training
            self.model.train()
            train_losses = []
            
            progress_bar = tqdm(train_loader, desc="Training")
            for batch in progress_bar:
                # Unpack batch
                text_emb, image_emb, gt_emb, labels = batch
                
                loss = self.train_step(
                    text_emb,
                    image_emb,
                    gt_emb,
                    labels
                )
                train_losses.append(loss)
                progress_bar.set_postfix({'loss': f'{loss:.4f}'})
            
            avg_train_loss = np.mean(train_losses)
            
            # Validation
            self.model.eval()
            val_losses = []
            val_accuracies = []
            
            with torch.no_grad():
                for batch in tqdm(val_loader, desc="Validation"):
                    # Unpack batch
                    text_emb, image_emb, gt_emb, labels = batch
                    
                    metrics = self.evaluate(
                        text_emb,
                        image_emb,
                        gt_emb,
                        labels
                    )
                    val_losses.append(metrics['loss'])
                    val_accuracies.append(metrics['accuracy'])
            
            avg_val_loss = np.mean(val_losses)
            avg_val_accuracy = np.mean(val_accuracies)
            
            # Log results
            print(f"\nEpoch {epoch} Results:")
            print(f"  Train Loss: {avg_train_loss:.4f}")
            print(f"  Val Loss:   {avg_val_loss:.4f}")
            print(f"  Val Acc:    {avg_val_accuracy:.3f}")
            
            history['train_loss'].append(avg_train_loss)
            history['val_loss'].append(avg_val_loss)
            history['val_accuracy'].append(avg_val_accuracy)
            
            # Early stopping check
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                print(f"  [SAVED] New best model!")
            else:
                patience_counter += 1
                print(f"  [WARNING] No improvement (patience: {patience_counter}/{patience})")
                
                if patience_counter >= patience:
                    print(f"\n[STOP] Early stopping triggered!")
                    break
        
        return history


def create_fusion_training_data(
    clip_model,
    train_data,
    image_dir,
    num_negatives_per_positive: int = 3
):
    """
    Create training pairs for fusion network.
    
    Strategy:
    - Positive: Query → Correct diagram (label=1)
    - Hard Negatives: Query → High CLIP score but wrong diagram (label=0)
    
    Args:
        clip_model: CLIPEmbedder instance
        train_data: List of training diagrams
        image_dir: Path to images
        num_negatives_per_positive: Ratio of negatives to positives
    
    Returns:
        List of training examples
    """
    from PIL import Image
    from tqdm import tqdm
    
    print("Creating fusion training data...")
    
    training_examples = []
    
    # First, embed all diagrams for negative sampling
    print("Embedding all diagrams...")
    all_embeddings = []
    valid_diagrams = []
    
    for diagram in tqdm(train_data):
        img_path = image_dir / diagram['image']
        if not img_path.exists():
            continue
        
        try:
            image = Image.open(img_path).convert('RGB')
            text_emb = clip_model.encode_text(diagram['caption'])
            img_emb = clip_model.encode_image(image)
            
            all_embeddings.append({
                'text': text_emb,
                'image': img_emb,
                'diagram': diagram
            })
            valid_diagrams.append(diagram)
        except:
            continue
    
    print(f"Embedded {len(all_embeddings)} diagrams")
    
    # Create positive and negative pairs
    print("Creating training pairs...")
    for i, emb_data in enumerate(tqdm(all_embeddings)):
        query_text_emb = emb_data['text']
        query_image_emb = emb_data['image']
        
        # Positive pair: same diagram
        training_examples.append({
            'query_text_embed': query_text_emb,
            'retrieved_image_embed': query_image_emb,
            'gt_embed': query_image_emb,  # Should match itself
            'label': 1
        })
        
        # Hard negatives: find similar but wrong diagrams
        # Compute similarities
        query_combined = 0.5 * query_text_emb + 0.5 * query_image_emb
        
        similarities = []
        for j, other_emb_data in enumerate(all_embeddings):
            if i == j:
                continue
            other_combined = 0.5 * other_emb_data['text'] + 0.5 * other_emb_data['image']
            sim = np.dot(query_combined, other_combined)
            similarities.append((j, sim))
        
        # Get top similar (hard negatives)
        similarities.sort(key=lambda x: x[1], reverse=True)
        hard_negatives = similarities[:num_negatives_per_positive]
        
        for neg_idx, _ in hard_negatives:
            neg_emb_data = all_embeddings[neg_idx]
            
            training_examples.append({
                'query_text_embed': query_text_emb,
                'retrieved_image_embed': neg_emb_data['image'],
                'gt_embed': query_image_emb,  # Should still match original
                'label': 0  # Wrong match
            })
    
    print(f"Created {len(training_examples)} training examples")
    print(f"  Positive: {sum(1 for ex in training_examples if ex['label'] == 1)}")
    print(f"  Negative: {sum(1 for ex in training_examples if ex['label'] == 0)}")
    
    return training_examples


# Example usage function
def train_fusion_model_example():
    """Example of how to train the fusion model"""
    
    # Initialize model
    fusion_model = AdaptiveFusionNetwork(embed_dim=512)
    trainer = FusionTrainer(fusion_model, learning_rate=1e-4)
    
    # Training loop (pseudo-code)
    # for epoch in range(num_epochs):
    #     for batch in train_loader:
    #         loss = trainer.train_step(
    #             batch['query_text_embed'],
    #             batch['retrieved_image_embed'],
    #             batch['gt_embed'],
    #             batch['label']
    #         )
    #     
    #     # Evaluate
    #     metrics = trainer.evaluate(val_text, val_image, val_gt, val_labels)
    #     print(f"Epoch {epoch}: Loss={metrics['loss']:.4f}, Acc={metrics['accuracy']:.3f}")
    
    return fusion_model
