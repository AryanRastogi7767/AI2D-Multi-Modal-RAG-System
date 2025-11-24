# Presentation: AI2D Multi-Modal RAG System

---

## Slide 1: Title Slide

**Title:** AI2D Multi-Modal RAG System
**Subtitle:** Advanced Scientific Diagram Understanding with Explainable Retrieval
**Presenter:** [Your Name]
**Date:** November 24, 2025
**Course:** Advanced NLP

---

## Slide 2: The Problem

**Scientific Diagrams are Hard**
*   **Complexity:** Contain visual structures, text labels, and implicit relationships.
*   **Limitation:** Standard models (like basic CLIP) fail to capture fine-grained scientific details.
*   **Goal:** Build a system that *truly understands* and *explains* scientific diagrams, not just matches pixels.

---

## Slide 3: Our Solution

**A Specialized RAG Pipeline**
*   **Domain-Specific:** Fine-tuned on the AI2D dataset (4,903 diagrams).
*   **Two-Stage Retrieval:** Fast recall + High-precision re-ranking.
*   **Explainable:** "Glass box" AI that visualizes its attention.
*   **Adaptive:** Smartly weights text vs. image based on the query.

---

## Slide 4: Innovation 1 - Explainable Retrieval

**"Why did you retrieve this?"**
*   **Attention Heatmaps:** We visualize exactly where the model looks (e.g., focusing on the *mitochondria* when asked about energy).
*   **Token Matching:** Highlight key terms shared between query and diagram.
*   **Score Breakdown:**
    *   *CLIP Score:* Semantic similarity.
    *   *Cross-Encoder Score:* Deep contextual relevance.

---

## Slide 5: Innovation 2 - Adaptive Multi-Modal Fusion

**Beyond Fixed Weights**
*   **Problem:** 50% Text + 50% Image is rarely optimal.
*   **Solution:** `AdaptiveFusionNetwork` (Learned MLP).
*   **How it works:**
    *   *Visual Query:* "Find diagrams with this structure" $\rightarrow$ **High Image Weight**.
    *   *Conceptual Query:* "Explain the process" $\rightarrow$ **High Text Weight**.

---

## Slide 6: Innovation 3 - Hard Negative Mining

**Learning from Mistakes**
*   **Strategy:** We mined "Hard Negatives" - diagrams that are *confusingly similar* but *semantically different* (e.g., different cell types).
*   **Result:** Forced the model to learn fine-grained distinctions.
*   **Impact:** Boosted Hit@5 from **77.3%** to **93.8%**.

---

## Slide 7: System Architecture

**Two-Stage Pipeline**

1.  **Ingestion:** Qwen2-VL Captioning $\rightarrow$ Fine-tuned CLIP Embeddings $\rightarrow$ ChromaDB.
2.  **Stage 1 (Recall):** CLIP retrieves top-20 candidates (~50ms).
3.  **Stage 2 (Precision):** Cross-Encoder re-ranks to top-5 (Deep semantic check).
4.  **Generation:** Gemini/Ollama generates the final answer citing diagrams.

---

## Slide 8: Performance Results

**State-of-the-Art Accuracy**

| Method | Hit@5 | Improvement |
| :--- | :--- | :--- |
| Baseline CLIP | 52.3% | - |
| Fine-tuned CLIP | 77.3% | +25% |
| Hard-Mined CLIP | 93.8% | +16% |
| **Ours (Full Pipeline)** | **98.9%** | **Near Perfect** |

*Tested on 981 held-out diagrams.*

---

## Slide 9: Demo / Key Features

*   **Smart Routing:** Automatically switches between Local LLM (Speed) and Cloud LLM (Reasoning) based on query difficulty.
*   **Interactive UI:** Streamlit app with "Explain This Result" toggle.
*   **Multi-Modal:** Supports Text-to-Image, Image-to-Image, and Combined queries.

---

## Slide 10: Conclusion

**Summary**
*   We built a **production-ready**, **explainable**, and **highly accurate** RAG system.
*   Solved the "Black Box" problem with attention visualization.
*   Achieved **98.9% accuracy** through novel hard negative mining and re-ranking.

**Future Work**
*   End-to-end joint training.
*   Video/Animation support.

---

**Thank You!**
*Questions?*
