# AI2D Multi-Modal RAG System 🧠✨

![Status](https://img.shields.io/badge/Status-Production%20Ready-success)
![Python](https://img.shields.io/badge/Python-3.9+-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Hit@5](https://img.shields.io/badge/Hit%405-98.9%25-brightgreen)

> **A state-of-the-art Retrieval-Augmented Generation (RAG) system purpose-built for scientific diagram understanding.**
---
**Team Members:**
- Aryan Rastogi - MT2024026
- Harshal Gujarathi - MT2024055
- Mohit Sharma - MT2024091
---

## 🚀 Executive Summary

The **AI2D Multi-Modal RAG System** is an advanced NLP solution designed to interpret and retrieve complex scientific diagrams (e.g., cellular processes, anatomical structures, food webs). Unlike generic RAG systems that treat images as opaque files, our system understands the *semantic meaning* of visual structures.

By integrating **Fine-tuned CLIP embeddings**, **Hard Negative Mining**, **Adaptive Multi-Modal Fusion**, and **Explainable AI**, we have achieved a **98.9% Hit@5** rate on the AI2D dataset, surpassing the baseline by over 46%. This system not only retrieves the right diagrams but also *explains why* it retrieved them, bridging the gap between high performance and user trust.

---

## ✨ Key Features

### 1. 🔍 Explainable Retrieval (XAI)
A "black box" retrieval system is insufficient for education. Our system provides transparency:
*   **Attention Heatmaps:** Visualizes exactly which regions of the diagram matched your query.
*   **Textual Explanations:** Breaks down the relevance score into CLIP similarity and Cross-Encoder ranking.
*   **Token Matching:** Highlights which scientific terms in your query matched the diagram's caption.

### 2. ⛏️ Hard Negative Mining
We don't just train on random negatives. We use a **Hard Negative Mining** strategy to find diagrams that are *confusingly similar* (e.g., a plant cell vs. an animal cell) and force the model to learn the subtle distinctions. This boosted our accuracy by over 16%.

### 3. ⚖️ Adaptive Multi-Modal Fusion
Not all queries are equal. Some are visual ("find diagrams like this"), while others are semantic ("explain the Krebs cycle"). Our **Adaptive Fusion Network** dynamically learns the optimal weight ($\alpha, \beta$) for text vs. image embeddings for *every single query*.

### 4. 🏆 Two-Stage Retrieval Pipeline
We combine speed and precision:
*   **Stage 1 (Fast Recall):** Fine-tuned CLIP + ChromaDB retrieves the top-20 candidates in ~50ms.
*   **Stage 2 (High Precision):** A Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) re-ranks these candidates to find the absolute best matches, achieving near-perfect accuracy.

---

## 🏗️ System Architecture

The system follows a modular architecture divided into **Ingestion**, **Retrieval**, and **Generation** phases.

```mermaid
graph TD
    subgraph "Phase 1: Ingestion (Offline)"
        Raw[Raw AI2D Dataset] -->|Qwen2-VL| Caps[Enhanced Captions]
        Raw -->|Contrastive Learning| CLIP[Fine-Tuned CLIP Model]
        Caps --> CLIP
        CLIP -->|Embed| Chroma[ChromaDB Vector Store]
    end

    subgraph "Phase 2: Retrieval (Online)"
        User[User Query] -->|Classify| Router{Smart Router}
        Router -->|Easy| Local[Local LLM]
        Router -->|Hard| Cloud[Cloud LLM]
        
        User -->|Encode| QueryEmb[Query Embedding]
        QueryEmb -->|Search| Chroma
        Chroma -->|Top-20| Candidates[Candidate Diagrams]
        
        Candidates -->|Cross-Encoder| Rerank[Re-Ranking Module]
        Rerank -->|Top-5| Final[Top Results]
    end

    subgraph "Phase 3: Generation & Explanation"
        Final -->|Context| LLM[Answer Generator]
        Final -->|Attention Map| Explain[Explainability Module]
        LLM --> Answer[Final Answer]
        Explain --> Viz[Visual Explanation]
    end
```

---

## 📊 Performance

We rigorously evaluated the system on a held-out test set of **981 diagrams**.

| Metric | Baseline CLIP | Fine-Tuned CLIP | Hard-Mined CLIP | **Ours (Re-Ranked)** |
| :--- | :--- | :--- | :--- | :--- |
| **Hit@1** | 27.0% | 50.2% | 71.3% | **98.1%** |
| **Hit@5** | 52.3% | 77.3% | 93.8% | **98.9%** |
| **MRR** | 0.381 | 0.615 | 0.809 | **0.984** |

> **Impact:** Our domain-specific optimizations improved the Hit@5 rate from a mediocre 52.3% to a near-perfect **98.9%**.

---

## 🛠️ Installation & Setup

### Prerequisites
*   Python 3.9+
*   [Ollama](https://ollama.ai) (optional, for local LLM support)

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/multi-modal-rag.git
cd multi-modal-rag
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Environment
Create a `.env` file from the example template:
```bash
cp .env.example .env
```
Open `.env` and add your Gemini API key:
```bash
GEMINI_API_KEY=your_api_key_here
```

### 4. (Optional) Setup Local LLM
If you want to use the local routing feature:
```bash
ollama pull llava
```

---

## 🖥️ Usage

Run the Streamlit application:
```bash
streamlit run app/app.py
```

### Query Modes
1.  **📝 Text Query:** Ask questions like "What are the parts of a volcano?" or "Explain the water cycle."
2.  **🖼️ Image Query:** Upload a diagram to find similar ones in the database.
3.  **✨ Multi-Modal:** Combine text and image for precise, context-aware retrieval.

### Smart Features
*   **Explain This Result:** Click the button on any result to see the attention heatmap and reasoning.
*   **Re-Ranking Toggle:** Enable/disable the Cross-Encoder in the sidebar to see the difference in quality.
*   **Smart Routing:** The system automatically routes simple questions to the local LLM and complex ones to the cloud.

---

## 📂 Project Structure

```
rag/
├── app/                                  # Streamlit Application
│   ├── app.py                            # Main UI
│   ├── clip_utils.py                     # CLIP & Explainability Logic
│   ├── fusion_model.py                   # Adaptive Fusion Network
│   ├── reranker.py                       # Cross-Encoder Module
│   └── ...
├── data/                                 # Data & Models
│   ├── ai2d/                             # Dataset
│   ├── models/                           # Fine-tuned Checkpoints
│   └── chroma_clip_finetuned/            # Vector Database
├── scripts/                              # Utility Scripts
│   ├── mine_hard_negatives.py            # Hard Negative Mining
│   └── regenerate_chromadb.py            # DB Generation
├── notebooks/                            # Experiments
├── ARCHITECTURE.md                       # Detailed System Design
├── PROJECT_REPORT.md                     # Full Technical Report
└── requirements.txt                      # Dependencies
```

---

## 📜 License

This project is for educational purposes. The AI2D dataset is subject to the Allen Institute for Artificial Intelligence terms of use.

---

**Authors:** Aryan Rastogi & Team  
**Course:** Advanced NLP
