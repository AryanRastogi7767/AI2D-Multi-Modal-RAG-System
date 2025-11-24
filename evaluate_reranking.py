"""
Evaluate CLIP + Cross-Encoder Re-Ranking Performance

This script follows the SAME evaluation methodology as the CLIP fine-tuned model evaluation:
- Uses the same test set (981 diagrams from ai2d_caption_enhanced.json with 80/20 split)
- Same task: Text-to-Image retrieval (caption → find correct diagram)
- Same metrics: Hit Rate @ K (1, 3, 5, 10) and Mean Reciprocal Rank (MRR)
- Same evaluation function: evaluate_text_to_image_retrieval()

The only difference: We add cross-encoder re-ranking as a second stage after CLIP retrieval.

Usage:
  python evaluate_reranking.py                              # Uses default model from config
  python evaluate_reranking.py --model clip-ai2d-best       # Evaluate specific model
  python evaluate_reranking.py --model clip-ai2d-hardmining # Evaluate hard-mined model
"""

import json
import torch
import numpy as np
import argparse
from pathlib import Path
from tqdm import tqdm
from PIL import Image
from sklearn.model_selection import train_test_split

# Import project modules
from app.clip_utils import CLIPEmbedder
from app.reranker import CrossEncoderReranker
import config


def load_test_data(enhanced_captions_path, image_dir):
    """
    Load test dataset using SAME methodology as CLIP fine-tuning:
    1. Load ai2d_caption_enhanced.json
    2. Filter valid diagrams (image exists, caption > 10 chars)
    3. 80/20 split with random_state=42
    4. Use the 20% test split
    """
    print(f"Loading enhanced captions from: {enhanced_captions_path}")
    with open(enhanced_captions_path, 'r') as f:
        enhanced_data = json.load(f)
    print(f"Loaded {len(enhanced_data)} total diagrams")
    
    # Filter valid diagrams (SAME as notebook)
    print("\nFiltering valid diagrams...")
    valid_diagrams = []
    for d in enhanced_data:
        img_path = image_dir / d['image']
        if img_path.exists() and len(d['caption']) > 10:
            valid_diagrams.append(d)
    
    print(f"Valid diagrams: {len(valid_diagrams)} / {len(enhanced_data)}")
    
    # Split: 80% train, 20% test (SAME as notebook)
    print("\nSplitting data (80% train / 20% test, random_state=42)...")
    train_data, test_data = train_test_split(
        valid_diagrams, 
        test_size=0.2, 
        random_state=42
    )
    
    print(f"  Train: {len(train_data)} diagrams")
    print(f"  Test: {len(test_data)} diagrams")
    print(f"Using test split: {len(test_data)} samples")
    
    return test_data


def evaluate_text_to_image_retrieval(test_data, clip_embedder, image_base_dir, top_k_values=[1, 3, 5, 10]):
    """
    Proper evaluation: text captions retrieve correct images
    
    SAME EXACT FUNCTION as in clip-baseline-fine-tuned.ipynb
    
    For each text query, find most similar images.
    Correct answer is the image at the same index.
    This tests CLIP's cross-modal matching ability.
    """
    print("\nEvaluating CLIP-only retrieval...")
    print(f"   Test set: {len(test_data)} diagrams\n")
    
    n = len(test_data)
    
    # Generate text embeddings
    print("Generating text embeddings...")
    text_embeddings = []
    with torch.no_grad():
        for sample in tqdm(test_data, desc="Text embeddings"):
            text_emb = clip_embedder.encode_text(sample['caption'])
            text_embeddings.append(text_emb)
    text_embeddings = np.array(text_embeddings)
    
    # Generate image embeddings
    print("\nGenerating image embeddings...")
    image_embeddings = []
    with torch.no_grad():
        for sample in tqdm(test_data, desc="Image embeddings"):
            img_path = image_base_dir / sample['image']
            img = Image.open(img_path).convert('RGB')
            img_emb = clip_embedder.encode_image(img)
            image_embeddings.append(img_emb)
    image_embeddings = np.array(image_embeddings)
    
    print(f"Text embeddings: {text_embeddings.shape}")
    print(f"Image embeddings: {image_embeddings.shape}")
    
    # Compute similarity matrix: text queries x image targets
    similarity_matrix = text_embeddings @ image_embeddings.T
    
    # Metrics
    hit_rates = {k: 0 for k in top_k_values}
    reciprocal_ranks = []
    
    # For each text query
    for i in range(n):
        # Get similarity scores for this query
        scores = similarity_matrix[i]
        
        # Rank by similarity (higher = more similar)
        ranked_indices = np.argsort(-scores)
        
        # Find position of correct image (same index as query)
        top_k_indices = ranked_indices[:max(top_k_values)]
        
        if i in top_k_indices:
            rank_position = np.where(top_k_indices == i)[0][0] + 1
        else:
            rank_position = n + 1
        
        # Update metrics
        for k in top_k_values:
            if rank_position <= k:
                hit_rates[k] += 1
        
        reciprocal_ranks.append(1.0 / rank_position if rank_position <= max(top_k_values) else 0.0)
    
    results = {
        'hit_rate': {k: (hit_rates[k] / n) * 100 for k in top_k_values},
        'mrr': np.mean(reciprocal_ranks)
    }
    
    return results


def evaluate_with_reranking(test_data, clip_embedder, reranker, image_base_dir, top_k_values=[1, 3, 5, 10]):
    """
    Evaluate CLIP + Cross-Encoder Re-Ranking
    
    Two-stage process:
    1. CLIP retrieves top-20 candidates for each query
    2. Cross-encoder re-ranks to top-5
    
    Then evaluate using the same metrics as CLIP-only evaluation.
    """
    print("\nEvaluating CLIP + Cross-Encoder Re-Ranking...")
    print(f"   Stage 1: CLIP retrieves top-{config.RERANK_TOP_K}")
    print(f"   Stage 2: Cross-encoder re-ranks to top-5")
    print(f"   Test set: {len(test_data)} diagrams\n")
    
    n = len(test_data)
    
    # First, generate ALL embeddings (same as baseline)
    print("Generating text embeddings...")
    text_embeddings = []
    with torch.no_grad():
        for sample in tqdm(test_data, desc="Text embeddings"):
            text_emb = clip_embedder.encode_text(sample['caption'])
            text_embeddings.append(text_emb)
    text_embeddings = np.array(text_embeddings)
    print(f"Text embeddings: {text_embeddings.shape}")
    
    print("\nGenerating image embeddings...")
    image_embeddings = []
    with torch.no_grad():
        for sample in tqdm(test_data, desc="Image embeddings"):
            img_path = image_base_dir / sample['image']
            img = Image.open(img_path).convert('RGB')
            img_emb = clip_embedder.encode_image(img)
            image_embeddings.append(img_emb)
    image_embeddings = np.array(image_embeddings)
    print(f"Image embeddings: {image_embeddings.shape}")
    
    # Metrics
    hit_rates = {k: 0 for k in top_k_values}
    reciprocal_ranks = []
    
    print("\nRunning two-stage retrieval for each query...")
    
    # For each text query
    for i in tqdm(range(n), desc="Evaluating"):
        query_text = test_data[i]['caption']
        query_embedding = text_embeddings[i]
        
        # Stage 1: CLIP retrieval (top-20)
        similarities = query_embedding @ image_embeddings.T
        top_k_indices = np.argsort(-similarities)[:config.RERANK_TOP_K]
        
        # Prepare documents for re-ranking
        documents = []
        for idx in top_k_indices:
            documents.append({
                'text': test_data[idx]['caption'],
                'metadata': {'image': test_data[idx]['image']},
                'distance': 1 - similarities[idx],  # Convert similarity to distance
                'original_index': idx
            })
        
        # Stage 2: Cross-encoder re-ranking (to top-5)
        reranked_docs = reranker.rerank(query_text, documents, top_k=5)
        
        # Get final top-5 indices after re-ranking
        reranked_indices = [doc['original_index'] for doc in reranked_docs]
        
        # Find position of correct image (index i)
        if i in reranked_indices:
            rank_position = reranked_indices.index(i) + 1
        else:
            # Check if it was in the CLIP top-20 but not in re-ranked top-5
            if i in top_k_indices:
                # It was demoted by re-ranking
                rank_position = 6  # Worse than 5
            else:
                # It wasn't even in CLIP top-20
                rank_position = n + 1
        
        # Update metrics
        for k in top_k_values:
            if rank_position <= k:
                hit_rates[k] += 1
        
        reciprocal_ranks.append(1.0 / rank_position if rank_position <= max(top_k_values) else 0.0)
    
    results = {
        'hit_rate': {k: (hit_rates[k] / n) * 100 for k in top_k_values},
        'mrr': np.mean(reciprocal_ranks)
    }
    
    return results


def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Evaluate CLIP models with optional re-ranking')
    parser.add_argument('--model', type=str, default=None, 
                       help='Model name (e.g., clip-ai2d-best, clip-ai2d-hardmining). If not specified, uses config.CLIP_MODEL')
    parser.add_argument('--no-rerank', action='store_true',
                       help='Skip cross-encoder re-ranking (CLIP-only evaluation)')
    args = parser.parse_args()
    
    # Determine which model to use
    if args.model:
        model_name = f"data/models/{args.model}"
    else:
        model_name = config.CLIP_MODEL
    
    print("="*80)
    print("CLIP + CROSS-ENCODER RE-RANKING EVALUATION")
    print("="*80)
    print(f"Model: {model_name}")
    print(f"Re-ranking: {'Disabled' if args.no_rerank else 'Enabled'}")
    print(f"Following the SAME methodology as: notebooks/clip-baseline-fine-tuned.ipynb")
    print(f"  • Same test set: ai2d_caption_enhanced.json (80/20 split → ~981 test diagrams)")
    print(f"  • Same task: Text-to-Image retrieval (caption → find correct diagram)")
    print(f"  • Same metrics: Hit Rate @ K (1, 3, 5, 10) and MRR")
    print("="*80)
    
    # Paths
    project_root = Path(__file__).parent
    enhanced_captions_file = project_root / "data" / "ai2d" / "ai2d_caption_enhanced.json"
    image_base_dir = project_root / "AI2D-Caption" / "ai2d_images"
    
    # Load test data (using same split methodology)
    test_data = load_test_data(enhanced_captions_file, image_base_dir)
    
    # Load models
    print(f"\nLoading CLIP model: {model_name}")
    clip_embedder = CLIPEmbedder(
        model_name=model_name,
        device='cpu'  # Use CPU for consistency with Streamlit app
    )
    print("CLIP model loaded")
    
    if not args.no_rerank:
        print(f"\nLoading cross-encoder: {config.CROSS_ENCODER_MODEL}")
        reranker = CrossEncoderReranker()
        print("Cross-encoder loaded")
    else:
        reranker = None
    
    # Evaluate
    if not args.no_rerank:
        # With re-ranking
        reranking_results = evaluate_with_reranking(
            test_data, 
            clip_embedder, 
            reranker, 
            image_base_dir
        )
        results_label = "CLIP + Cross-Encoder Re-Ranking"
    else:
        # CLIP-only baseline
        reranking_results = evaluate_text_to_image_retrieval(
            test_data,
            clip_embedder,
            image_base_dir
        )
        results_label = "CLIP-Only (Baseline)"
    
    # Display results
    print("\n" + "="*80)
    print(f"RESULTS: {results_label}")
    print(f"Model: {model_name}")
    print("="*80)
    print(f"Test set size: {len(test_data)} diagrams")
    print(f"Task: Text captions → Find correct diagram")
    if not args.no_rerank:
        print(f"Method: CLIP (top-20) → Cross-Encoder (re-rank to top-5)\n")
    else:
        print(f"Method: CLIP-only retrieval\n")
    
    print("Hit Rate @ K:")
    for k, rate in reranking_results['hit_rate'].items():
        print(f"  @ {k:2d}: {rate:6.2f}%")
    
    print(f"\nMean Reciprocal Rank (MRR): {reranking_results['mrr']:.4f}")
    print("="*80)
    
    # Compare with baseline (from notebook results)
    print("\n" + "="*80)
    print("COMPARISON WITH PREVIOUS RESULTS")
    print("="*80)
    print("\nFrom notebooks/clip-baseline-fine-tuned.ipynb:")
    print("\nBaseline CLIP (pre-trained):")
    print("  Hit@1: 27.01%  |  Hit@3: 44.14%  |  Hit@5: 52.29%  |  Hit@10: 64.93%")
    print("  MRR: 0.3812")
    
    print("\nFine-tuned CLIP:")
    print("  Hit@1: 50.15%  |  Hit@3: 67.79%  |  Hit@5: 77.27%  |  Hit@10: 86.95%")
    print("  MRR: 0.6146")
    
    print("\nCLIP + Cross-Encoder Re-Ranking (NEW):")
    print(f"  Hit@1: {reranking_results['hit_rate'][1]:6.2f}%  |  " +
          f"Hit@3: {reranking_results['hit_rate'][3]:6.2f}%  |  " +
          f"Hit@5: {reranking_results['hit_rate'][5]:6.2f}%  |  " +
          f"Hit@10: {reranking_results['hit_rate'][10]:6.2f}%")
    print(f"  MRR: {reranking_results['mrr']:.4f}")
    
    # Calculate improvements
    finetuned_hit5 = 77.27
    reranking_hit5 = reranking_results['hit_rate'][5]
    improvement = reranking_hit5 - finetuned_hit5
    
    print("\n" + "-"*80)
    print("IMPROVEMENT ANALYSIS:")
    print(f"  Re-ranking vs Fine-tuned CLIP: {improvement:+.2f}% (Hit@5)")
    
    if improvement > 5:
        print(f"  SIGNIFICANT IMPROVEMENT! Re-ranking adds {improvement:.2f}% to Hit@5")
    elif improvement > 0:
        print(f"  Positive improvement of {improvement:.2f}%")
    else:
        print(f"  Warning: Re-ranking did not improve Hit@5 (change: {improvement:.2f}%)")
    print("="*80)
    
    # Save results
    output_file = project_root / "data" / "reranking_evaluation_results.json"
    results_to_save = {
        'test_set_size': len(test_data),
        'method': 'CLIP + Cross-Encoder Re-Ranking',
        'clip_model': str(config.CLIP_MODEL),
        'cross_encoder_model': config.CROSS_ENCODER_MODEL,
        'rerank_top_k': config.RERANK_TOP_K,
        'results': {
            'hit_rate': {str(k): v for k, v in reranking_results['hit_rate'].items()},
            'mrr': float(reranking_results['mrr'])
        },
        'comparison': {
            'baseline_clip_hit5': 52.29,
            'finetuned_clip_hit5': 77.27,
            'reranking_hit5': float(reranking_hit5),
            'improvement_vs_finetuned': float(improvement)
        }
    }
    
    with open(output_file, 'w') as f:
        json.dump(results_to_save, f, indent=2)
    
    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
