"""
CLIP Utilities for Multi-Modal Embeddings
Handles both image and text encoding using OpenAI CLIP
"""

import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import numpy as np
from typing import Union, List, Dict, Tuple
import logging
import matplotlib.pyplot as plt
from scipy.ndimage import zoom

logger = logging.getLogger(__name__)


class CLIPEmbedder:
    """
    Wrapper for CLIP model to generate embeddings for images and text.
    Provides unified interface for multi-modal encoding.
    
    By default, uses fine-tuned CLIP model trained on AI2D dataset:
    - 77.3% Hit Rate @ 5 (vs 52.3% baseline)
    - 50.2% Hit Rate @ 1 (vs 27.0% baseline)
    - 0.615 MRR (vs 0.381 baseline)
    """
    
    def __init__(self, model_name: str = "./data/models/clip-ai2d-best", device: str = None):
        """
        Initialize CLIP model and processor.
        
        Args:
            model_name: HuggingFace model identifier
            device: Device to run model on (cuda/mps/cpu). Auto-detected if None.
        """
        self.model_name = model_name
        
        # Auto-detect device
        if device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device
            
        logger.info(f"Loading CLIP model: {model_name} on {self.device}")
        
        # Load model and processor
        self.model = CLIPModel.from_pretrained(model_name)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()  # Set to evaluation mode
        
        logger.info(f"CLIP model loaded successfully")
    
    def encode_image(self, image: Union[Image.Image, str]) -> np.ndarray:
        """
        Generate embedding for an image.
        
        Args:
            image: PIL Image object or path to image file
            
        Returns:
            numpy array of shape (embedding_dim,)
        """
        # Load image if path provided
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        
        # Ensure RGB format
        if image.mode != "RGB":
            image = image.convert("RGB")
        
        # Process and encode
        with torch.no_grad():
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)
            image_features = self.model.get_image_features(**inputs)
            
            # Normalize embeddings (important for cosine similarity)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            
        return image_features.cpu().numpy()[0]
    
    def encode_text(self, text: Union[str, List[str]]) -> np.ndarray:
        """
        Generate embedding for text.
        
        Args:
            text: String or list of strings to encode
            
        Returns:
            numpy array of shape (embedding_dim,) or (n_texts, embedding_dim)
        """
        # Handle single string
        is_single = isinstance(text, str)
        if is_single:
            text = [text]
        
        # Process and encode
        with torch.no_grad():
            inputs = self.processor(
                text=text, 
                return_tensors="pt", 
                padding=True, 
                truncation=True,
                max_length=77  # CLIP's maximum sequence length
            ).to(self.device)
            
            text_features = self.model.get_text_features(**inputs)
            
            # Normalize embeddings
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        embeddings = text_features.cpu().numpy()
        
        # Return single embedding if single text
        return embeddings[0] if is_single else embeddings
    
    def encode_multimodal(
        self, 
        text: str, 
        image: Union[Image.Image, str], 
        text_weight: float = 0.5
    ) -> np.ndarray:
        """
        Generate combined embedding from text and image.
        
        Args:
            text: Text description
            image: PIL Image or path
            text_weight: Weight for text embedding (0-1). Image weight = 1 - text_weight
            
        Returns:
            Combined embedding as numpy array
        """
        text_emb = self.encode_text(text)
        image_emb = self.encode_image(image)
        
        # Weighted combination
        combined = text_weight * text_emb + (1 - text_weight) * image_emb
        
        # Re-normalize
        combined = combined / np.linalg.norm(combined)
        
        return combined
    
    def compute_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            emb1, emb2: Normalized embeddings
            
        Returns:
            Similarity score (0-1, higher is more similar)
        """
        # Cosine similarity (embeddings are already normalized)
        similarity = np.dot(emb1, emb2)
        return float(similarity)
    
    def get_embedding_dim(self) -> int:
        """Get the dimension of CLIP embeddings."""
        return self.model.config.projection_dim
    
    def get_attention_maps(self, image: Union[Image.Image, str], text_query: str) -> np.ndarray:
        """
        Extract attention weights from CLIP vision transformer to show which image regions
        are most relevant to the text query.
        
        Args:
            image: PIL Image or path to image
            text_query: Text query to compare against
            
        Returns:
            2D attention map as numpy array
        """
        # Load image if path provided
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        
        # Process inputs
        inputs = self.processor(text=[text_query], images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Store attention weights
        attention_weights = []
        
        def hook_fn(module, input, output):
            # CLIP's self_attn returns (output, attention_weights)
            # attention_weights: [batch, num_heads, seq_len, seq_len]
            if isinstance(output, tuple) and len(output) > 1:
                attn = output[1]
                if attn is not None:
                    attention_weights.append(attn.detach())
        
        # Register hook on last attention layer of vision transformer
        try:
            hook = self.model.vision_model.encoder.layers[-1].self_attn.register_forward_hook(hook_fn)
            
            # Forward pass with output_attentions enabled
            with torch.no_grad():
                outputs = self.model.vision_model(
                    pixel_values=inputs['pixel_values'],
                    output_attentions=True
                )
            
            hook.remove()
            
            # Try to use output attentions if available
            if hasattr(outputs, 'attentions') and outputs.attentions is not None and len(outputs.attentions) > 0:
                # Use last layer attention
                attn_map = outputs.attentions[-1]  # [batch, num_heads, seq_len, seq_len]
                attn_map = attn_map.mean(dim=1)[0]  # Average over heads: [seq_len, seq_len]
                
                # Get attention from CLS token to all patches
                cls_attention = attn_map[0, 1:]  # [num_patches]
                
                # Reshape to 2D grid
                grid_size = int(np.sqrt(cls_attention.shape[0]))
                attention_grid = cls_attention.reshape(grid_size, grid_size)
                
                return attention_grid.cpu().numpy()
            
            elif attention_weights:
                # Use hook-captured attention
                attn_map = attention_weights[0].mean(dim=1)[0]  # [seq_len, seq_len]
                cls_attention = attn_map[0, 1:]
                grid_size = int(np.sqrt(cls_attention.shape[0]))
                attention_grid = cls_attention.reshape(grid_size, grid_size)
                return attention_grid.cpu().numpy()
            
            else:
                # Fallback: use gradient-based attention approximation
                logger.info("Using gradient-based attention approximation")
                attention_map = self._gradient_based_attention(image, text_query)
                
                # Check if we got uniform attention (fallback failed)
                if np.allclose(attention_map, 1/49, atol=0.001):
                    logger.warning("Gradient method returned uniform attention, trying patch-based similarity")
                    attention_map = self._patch_similarity_attention(image, text_query)
                
                return attention_map
                
        except Exception as e:
            logger.warning(f"Could not extract attention maps: {e}, using patch similarity")
            return self._patch_similarity_attention(image, text_query)
    
    def _gradient_based_attention(self, image: Image.Image, text_query: str) -> np.ndarray:
        """
        Fallback: Use gradient-based method to approximate attention.
        Computes which image patches contribute most to text-image similarity.
        """
        try:
            # Resize image to CLIP input size for consistent patch grid
            image_resized = image.resize((224, 224))
            
            # Process inputs
            inputs = self.processor(text=[text_query], images=image_resized, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Make pixel values require gradients
            pixel_values = inputs['pixel_values'].clone().requires_grad_(True)
            
            # Get embeddings with gradient tracking
            image_features = self.model.get_image_features(pixel_values=pixel_values)
            
            # Normalize for similarity computation
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            
            with torch.no_grad():
                text_features = self.model.get_text_features(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs['attention_mask']
                )
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            
            # Compute similarity
            similarity = (image_features @ text_features.T).squeeze()
            
            # Backward to get gradients
            similarity.backward()
            
            # Get gradients and compute importance
            grads = pixel_values.grad[0]  # [3, H, W]
            importance = grads.abs().mean(dim=0)  # Average over RGB channels: [H, W]
            
            # Divide into 7x7 patches (32x32 pixels each for 224x224 image)
            patch_size = 32
            num_patches = 7
            patch_importance = torch.zeros(num_patches, num_patches)
            
            for i in range(num_patches):
                for j in range(num_patches):
                    patch = importance[
                        i*patch_size:(i+1)*patch_size,
                        j*patch_size:(j+1)*patch_size
                    ]
                    patch_importance[i, j] = patch.mean()
            
            # Convert to numpy and normalize to [0, 1]
            attention_map = patch_importance.cpu().numpy()
            attention_map = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min() + 1e-8)
            
            logger.info(f"Gradient attention stats: min={attention_map.min():.4f}, max={attention_map.max():.4f}, mean={attention_map.mean():.4f}")
            
            return attention_map
            
        except Exception as e:
            logger.warning(f"Gradient-based attention failed: {e}")
            import traceback
            traceback.print_exc()
            # Final fallback: uniform attention
            return np.ones((7, 7)) / 49
    
    def _patch_similarity_attention(self, image: Image.Image, text_query: str) -> np.ndarray:
        """
        Compute attention by measuring similarity of image patches to the text query.
        Divides image into 7x7 grid and computes CLIP similarity for each patch.
        """
        try:
            # Resize to 224x224
            image_resized = image.resize((224, 224))
            
            # Get text embedding
            text_inputs = self.processor(text=[text_query], return_tensors="pt")
            text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
            
            with torch.no_grad():
                text_features = self.model.get_text_features(**text_inputs)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            
            # Create 7x7 grid of patch similarities
            patch_size = 32  # 224 / 7
            num_patches = 7
            attention_map = np.zeros((num_patches, num_patches))
            
            image_array = np.array(image_resized)
            
            for i in range(num_patches):
                for j in range(num_patches):
                    # Extract patch
                    patch = image_array[
                        i*patch_size:(i+1)*patch_size,
                        j*patch_size:(j+1)*patch_size
                    ]
                    
                    # Convert patch back to PIL Image
                    patch_img = Image.fromarray(patch.astype('uint8'))
                    
                    # Get patch embedding
                    patch_inputs = self.processor(images=patch_img, return_tensors="pt")
                    patch_inputs = {k: v.to(self.device) for k, v in patch_inputs.items()}
                    
                    with torch.no_grad():
                        patch_features = self.model.get_image_features(**patch_inputs)
                        patch_features = patch_features / patch_features.norm(dim=-1, keepdim=True)
                    
                    # Compute similarity
                    similarity = (patch_features @ text_features.T).item()
                    attention_map[i, j] = similarity
            
            # Normalize to [0, 1]
            attention_map = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min() + 1e-8)
            
            logger.info(f"Patch similarity attention stats: min={attention_map.min():.4f}, max={attention_map.max():.4f}, mean={attention_map.mean():.4f}")
            
            return attention_map
            
        except Exception as e:
            logger.warning(f"Patch similarity attention failed: {e}")
            import traceback
            traceback.print_exc()
            return np.ones((7, 7)) / 49
    
    def visualize_attention(
        self, 
        image: Union[Image.Image, str], 
        text_query: str, 
        attention_map: np.ndarray = None
    ) -> plt.Figure:
        """
        Create visualization with attention heatmap overlay.
        
        Args:
            image: PIL Image or path
            text_query: Query text for title
            attention_map: Pre-computed attention map (computed if None)
            
        Returns:
            Matplotlib figure
        """
        # Load image if needed
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        
        # Get attention map if not provided
        if attention_map is None:
            attention_map = self.get_attention_maps(image, text_query)
        
        # Upsample attention map to image size
        image_size = image.size
        upsampled = zoom(
            attention_map,
            (image_size[1] / attention_map.shape[0], image_size[0] / attention_map.shape[1]),
            order=1
        )
        
        # Create figure with two subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Original image
        ax1.imshow(image)
        ax1.set_title(f"Query: {text_query[:50]}...", fontsize=10, wrap=True)
        ax1.axis('off')
        
        # Attention overlay
        ax2.imshow(image, alpha=0.5)
        heatmap = ax2.imshow(upsampled, cmap='jet', alpha=0.6)
        ax2.set_title("Attention Heatmap (Red = High Relevance)", fontsize=10)
        ax2.axis('off')
        
        # Add colorbar
        plt.colorbar(heatmap, ax=ax2, fraction=0.046, pad=0.04)
        
        plt.tight_layout()
        return fig
    
    def explain_retrieval(
        self, 
        query: str, 
        retrieved_caption: str,
        clip_score: float,
        cross_encoder_score: float = None
    ) -> str:
        """
        Generate textual explanation for why a diagram was retrieved.
        
        Args:
            query: User's search query
            retrieved_caption: Caption of retrieved diagram
            clip_score: CLIP similarity score
            cross_encoder_score: Cross-encoder score (optional)
            
        Returns:
            Explanation string
        """
        explanation = f"**Retrieval Explanation:**\n\n"
        
        # Score analysis
        explanation += f"**Relevance Scores:**\n"
        explanation += f"- CLIP Similarity: {clip_score:.3f} (semantic embedding match)\n"
        if cross_encoder_score is not None:
            explanation += f"- Cross-Encoder: {cross_encoder_score:.3f} (deep contextual match)\n"
        
        # Token-level matching
        query_tokens = set(query.lower().split())
        caption_tokens = set(retrieved_caption.lower().split())
        
        # Find matching keywords
        matching_keywords = query_tokens.intersection(caption_tokens)
        
        if matching_keywords:
            explanation += f"\n**Matching Keywords:** {', '.join(sorted(matching_keywords))}\n"
        
        # Semantic concepts (simple heuristic)
        scientific_terms = {
            'cell', 'nucleus', 'mitochondria', 'membrane', 'energy', 'protein',
            'photosynthesis', 'respiration', 'DNA', 'chromosome', 'organism',
            'system', 'organ', 'tissue', 'molecule', 'atom', 'reaction',
            'cycle', 'process', 'structure', 'function', 'diagram'
        }
        
        query_concepts = query_tokens.intersection(scientific_terms)
        caption_concepts = caption_tokens.intersection(scientific_terms)
        shared_concepts = query_concepts.intersection(caption_concepts)
        
        if shared_concepts:
            explanation += f"\n**Scientific Concepts:** {', '.join(sorted(shared_concepts))}\n"
        
        # Relevance assessment
        explanation += f"\n**Assessment:**\n"
        if clip_score > 0.7:
            explanation += "- Very high semantic similarity\n"
        elif clip_score > 0.5:
            explanation += "- Good semantic match\n"
        else:
            explanation += "- Moderate similarity\n"
        
        if cross_encoder_score is not None:
            if cross_encoder_score > 3.0:
                explanation += "- Strong contextual relevance confirmed by re-ranking\n"
            elif cross_encoder_score > 0:
                explanation += "- Positive contextual match\n"
            else:
                explanation += "- Weak contextual alignment\n"
        
        return explanation
    
    def get_top_matching_regions(
        self, 
        image: Union[Image.Image, str], 
        text_query: str, 
        top_k: int = 3
    ) -> List[Tuple[int, int, float]]:
        """
        Identify top-k image regions most relevant to the query.
        
        Args:
            image: PIL Image or path
            text_query: Text query
            top_k: Number of top regions to return
            
        Returns:
            List of (row, col, attention_score) tuples
        """
        attention_map = self.get_attention_maps(image, text_query)
        
        # Flatten and get top-k indices
        flat_attention = attention_map.flatten()
        top_indices = np.argsort(flat_attention)[-top_k:][::-1]
        
        # Convert to 2D coordinates
        top_regions = []
        for idx in top_indices:
            row = idx // attention_map.shape[1]
            col = idx % attention_map.shape[1]
            score = flat_attention[idx]
            top_regions.append((row, col, score))
        
        return top_regions


# Convenience functions for backward compatibility
def encode_image(image: Union[Image.Image, str], model: CLIPEmbedder = None) -> np.ndarray:
    """Encode image using CLIP. Creates model if not provided."""
    if model is None:
        model = CLIPEmbedder()
    return model.encode_image(image)


def encode_text(text: Union[str, List[str]], model: CLIPEmbedder = None) -> np.ndarray:
    """Encode text using CLIP. Creates model if not provided."""
    if model is None:
        model = CLIPEmbedder()
    return model.encode_text(text)
