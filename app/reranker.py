"""
Cross-Encoder Re-Ranker for improved retrieval accuracy
Two-stage retrieval: CLIP (fast) → Cross-Encoder (accurate)
"""

from sentence_transformers import CrossEncoder
import numpy as np
from typing import List, Dict, Optional
import config


class CrossEncoderReranker:
    """
    Cross-encoder re-ranker for two-stage retrieval.
    
    Stage 1: CLIP retrieves top-K candidates (fast, semantic)
    Stage 2: Cross-encoder re-ranks candidates (accurate, contextual)
    """
    
    def __init__(self, model_name: str = None):
        """
        Initialize cross-encoder model.
        
        Args:
            model_name: Hugging Face model name (default from config)
        """
        self.model_name = model_name or config.CROSS_ENCODER_MODEL
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Lazy load the cross-encoder model"""
        try:
            print(f"Loading cross-encoder model: {self.model_name}")
            self.model = CrossEncoder(self.model_name)
            print("Cross-encoder loaded successfully")
        except Exception as e:
            print(f"Error loading cross-encoder: {e}")
            self.model = None
    
    def rerank(
        self, 
        query: str, 
        documents: List[Dict], 
        top_k: int = 5
    ) -> List[Dict]:
        """
        Re-rank documents using cross-encoder.
        
        Args:
            query: Search query text
            documents: List of documents from initial retrieval
            top_k: Number of top documents to return
        
        Returns:
            Re-ranked list of top_k documents with cross-encoder scores
        """
        if not self.model:
            print("Warning: Cross-encoder not loaded, returning original ranking")
            return documents[:top_k]
        
        if not documents:
            return []
        
        # Prepare query-document pairs for cross-encoder
        pairs = []
        for doc in documents:
            # Use document text/caption for re-ranking
            doc_text = doc.get('text', '')
            if not doc_text:
                # Fallback to metadata if text is empty
                doc_text = doc.get('metadata', {}).get('caption', '')
            pairs.append([query, doc_text])
        
        try:
            # Get cross-encoder scores
            scores = self.model.predict(pairs)
            
            # Add scores to documents
            for i, doc in enumerate(documents):
                doc['cross_encoder_score'] = float(scores[i])
                doc['clip_distance'] = doc.get('distance', 0)  # Preserve CLIP distance
            
            # Sort by cross-encoder score (higher is better)
            reranked_docs = sorted(
                documents, 
                key=lambda x: x['cross_encoder_score'], 
                reverse=True
            )
            
            return reranked_docs[:top_k]
        
        except Exception as e:
            print(f"Error during re-ranking: {e}")
            return documents[:top_k]
    
    def rerank_with_scores(
        self,
        query: str,
        documents: List[Dict],
        top_k: int = 5
    ) -> tuple[List[Dict], Dict]:
        """
        Re-rank and return documents with scoring statistics.
        
        Returns:
            (reranked_docs, stats_dict)
        """
        reranked = self.rerank(query, documents, top_k)
        
        if reranked and 'cross_encoder_score' in reranked[0]:
            scores = [doc['cross_encoder_score'] for doc in reranked]
            stats = {
                'mean_score': np.mean(scores),
                'max_score': np.max(scores),
                'min_score': np.min(scores),
                'score_range': np.max(scores) - np.min(scores)
            }
        else:
            stats = {}
        
        return reranked, stats
