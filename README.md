# 🎓 RAG Python Teaching Assistant

![Build Status](https://img.shields.io/badge/build%20status%20-%20passing-brightgreen)
![License](https://img.shields.io/badge/license%20-%20MIT-blue)
![Python](https://img.shields.io/badge/python%20-%203.9%2B-blue)
![Vector DB](https://img.shields.io/badge/vector%20search%20-%20FAISS-orange)
![LLM](https://img.shields.io/badge/LLM%20-%20Llama%203.1%20(Local)-purple)

An advanced, production-ready **Retrieval-Augmented Generation (RAG)** system designed to act as an intelligent teaching assistant. By combining semantic search with a local Large Language Model (LLM), this system provides grounded, hallucination-free explanations of Python programming concepts derived strictly from course materials.

---

## 🚀 Key Features

- **Hybrid Vector Retrieval**: Utilizes **FAISS** (Facebook AI Similarity Search) for high-performance vector indexing, with an intelligent **Pandas-based cosine similarity fallback** for extreme reliability.
- **Semantic Grounding**: Employs the `bge-m3` embedding model to ensure high-dimensional semantic alignment between student queries and lecture content.
- **Zero-Hallucination Guardrails**: Implements strict prompt engineering and similarity threshold filtering to ensure the LLM only answers based on the provided context.
- **Local-First Architecture**: Designed for privacy and cost-efficiency by running the entire pipeline (Embeddings + LLM) locally via **Ollama**.
- **Semantic Chunking**: Processes lecture transcripts into optimized semantic units, preserving context for fine-grained retrieval.

---

## 🏗️ System Architecture

The following diagram illustrates the end-to-end data flow from user query to grounded response:

```mermaid
graph TD
    A[User Query] --> B[Embedding Model: bge-m3]
    B --> C{Retrieval Backend}
    C -->|Option 1: FAISS| D[FAISS Vector Index]
    C -->|Option 2: Fallback| E[In-Memory Pandas Search]
    D --> F[Context Construction]
    E --> F
    F --> G[Prompt Engine: Context + Question]
    G --> H[LLM: Llama 3.1 via Ollama]
    H --> I[Grounded Answer]
```

---

## 🛠️ Engineering Trade-offs & Design Decisions

| Component | Chosen Approach | Advantage | Disadvantage |
| :--- | :--- | :--- | :--- |
| **Vector Store** | **FAISS** | Sub-millisecond similarity search; scales to millions of vectors. | Requires managing separate index and metadata files. |
| **Fallback** | **In-Memory (Pandas)** | Guarantees availability even if index files are corrupted or missing. | Linear search time ($O(n)$); slower for massive datasets. |
| **Deployment** | **Local (Ollama)** | Complete data privacy; zero API latency/costs. | Requires significant local GPU/CPU resources for optimal speed. |
| **Similarity** | **Cosine (via IndexFlatIP)** | Robust against varying document lengths; captures semantic intent. | Requires L2 normalization of vectors for accurate results. |

---

## 📦 Quick Start

### 1. Prerequisites
- [Python 3.9+](https://www.python.org/)
- [Ollama](https://ollama.com/) (for local LLM and Embedding execution)

### 2. Installation
```bash
# Clone the repository
git clone https://github.com/yourusername/rag-python-teaching-assistant.git
cd rag-python-teaching-assistant

# Install dependencies
pip install -r requirements.txt
```

### 3. Environment Setup
Create a `.env` file in the root directory:
```env
EMBED_URL=http://localhost:11434/api/embeddings
GEN_URL=http://localhost:11434/api/generate
MODEL_NAME=llama3.1
EMBEDDING_DIMENSION=1024
RETRIEVER_BACKEND=faiss
FAISS_INDEX_FILE=embeddings.faiss
METADATA_FILE=metadata.json
SIMILARITY_THRESHOLD=0.4
```

### 4. Build & Run
```bash
# 1. Pull required models via Ollama
ollama pull llama3.1
ollama pull bge-m3

# 2. Generate the vector database
python cli.py --embed

# 3. Start the assistant
python cli.py --serve
```

---

## 📂 Project Structure

```text
rag-python-teaching-assistant
├── adapters/                # Modular providers for LLM and Embeddings
├── json/                    # Source lecture transcripts (Semantic Chunks)
├── tests/                   # Pytest suite for retrieval and pipeline logic
├── app.py                   # FastAPI implementation for production deployment
├── cli.py                   # Command-line interface for management
├── config.py                # Centralized environment configuration
├── embedding_pipeline.py    # FAISS index & metadata generation logic
├── process_incoming.py      # Retrieval orchestration & context building
└── requirements.txt         # Core dependencies (FAISS, Pandas, Scikit-learn)
```

---

## ⚙️ Configuration & Customization

You can fine-tune the RAG performance by modifying the `.env` file or `config.py`:

- **`RETRIEVAL_TOP_K`**: Controls the number of context chunks injected into the prompt.
- **`SIMILARITY_THRESHOLD`**: Adjusts the strictness of retrieval (higher = more relevant, but potentially less info).
- **`RETRIEVER_BACKEND`**: Toggle between `faiss` and `in_memory`.

---

## 🤝 Contributing & License

Contributions are welcome! Please open an issue or submit a pull request for any improvements in retrieval accuracy or system latency.

**License**
This project is licensed under the **MIT License**.
```

```bash
# Example minimal usage in code
from process_incoming import get_retriever, create_embedding
from config import config

retriever = get_retriever()
query_vec = create_embedding(["How do while loops work?"], embedding_provider)[0]
context_chunks = retriever.retrieve(query_vec, top_k=3)
```
```
