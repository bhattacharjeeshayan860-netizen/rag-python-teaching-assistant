# 🎓 RAG Python Teaching Assistant

![Build Status](https://img.shields.io/badge/build%20status%20-%20passing-brightgreen)
![License](https://img.shields.io/badge/license%20-%20MIT-blue)
![Python](https://img.shields.io/badge/python%20-%203.9%2B-blue)
![Vector DB](https://img.shields.io/badge/vector%20search%20-%20FAISS-orange)
![LLM](https://img.shields.io/badge/LLM%20-%20Llama%203.1%20(Local)-purple)

Built by **Shayan Bhattacharjee**.

A local, practical **Retrieval-Augmented Generation (RAG)** project designed to act as an intelligent Python teaching assistant. The system uses semantic search over lecture content and a local LLM to answer student questions using only course material as context. The result is a grounded, beginner-friendly AI tutor that stays close to the source information and avoids unsupported answers.

---

## 🚀 Why this project?

This project is a strong example of a real-world AI application that combines:

- semantic retrieval using embeddings
- vector search for fast context lookup
- prompt engineering for grounded responses
- local inference using Ollama
- a clean API and CLI for experimentation and usage

It is especially useful for learning how RAG systems work in practice without depending on external cloud APIs.

---

## ✨ Key Features

- **Hybrid Retrieval Pipeline**: Uses **FAISS** for fast vector indexing and a reliable **Pandas cosine-similarity fallback** when needed.
- **Semantic Grounding**: Uses the `bge-m3` embedding model to match student questions with the most relevant lecture chunks.
- **Low-Hallucination Design**: Filtering and prompt constraints keep answers tied closely to provided source material.
- **Local-First Deployment**: Runs embedding and generation locally through **Ollama**, keeping the stack private and cost-efficient.
- **Academic Use Case**: Built specifically for teaching assistance using Python lecture content and timestamps.
- **Developer-Friendly Structure**: Includes CLI, API, config management, and tests for easier experimentation.

---

## 🏗️ System Architecture

The following diagram shows the end-to-end flow from a question to a grounded answer:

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

## 🔍 How the System Works

### 1. Lecture Chunking
Lecture material is split into chunks with metadata such as:

- lecture title
- video number
- text content
- start and end timestamps

This makes retrieval more precise and improves the quality of the context sent to the model.

### 2. Embedding Generation
Each chunk is converted into a vector embedding using a semantic embedding model. These vectors capture meaning so similar questions can retrieve similar lecture sections.

### 3. Retrieval
The user's question is embedded and compared with the stored lecture vectors. The most relevant chunks are selected using cosine similarity or FAISS search.

### 4. Prompt Construction
The selected chunks are injected into a prompt with strict instructions to answer only from the lecture context.

### 5. Answer Generation
The LLM produces a beginner-friendly explanation grounded in the retrieved material, with lecture references and timestamps when available.

---

## 🛠️ Engineering Trade-offs & Design Decisions

| Component | Chosen Approach | Benefit | Trade-off |
| :--- | :--- | :--- | :--- |
| **Vector Store** | **FAISS** | Fast similarity search for large data | Requires separate index and metadata files |
| **Fallback** | **In-Memory Pandas Search** | Works even when index files are missing or corrupted | Slower than FAISS for very large datasets |
| **Deployment** | **Local (Ollama)** | Privacy, low cost, and offline-friendly setup | Heavier local resource requirements |
| **Similarity** | **Cosine similarity** | Good for semantic relevance matching | Needs normalized vectors for best results |

---

## 📦 Project Structure

```text
rag-python-teaching-assistant
├── adapters/                 # LLM and embedding provider adapters
├── json/                     # Lecture transcript JSON files
├── logs/                     # Application logs
├── tests/                    # Pytest suite for retrieval and pipeline logic
├── app.py                    # FastAPI server for API-based usage
├── cli.py                    # Command-line interface for embeddings and serving
├── config.py                 # Environment-based configuration
├── embedding_pipeline.py     # Embedding generation and storage pipeline
├── process_incoming.py       # Retrieval and context construction logic
├── requirements.txt          # Python dependencies
├── README.md                 # Project documentation
├── LICENSE                   # Project license
└── .env                      # Local environment configuration (optional)
```

---

## 📥 Quick Start

### 1. Prerequisites

- [Python 3.9+](https://www.python.org/)
- [Ollama](https://ollama.com/)
- Basic familiarity with Python and local ML tooling

### 2. Install dependencies

```bash
git clone https://github.com/yourusername/rag-python-teaching-assistant.git
cd rag-python-teaching-assistant
pip install -r requirements.txt
```

### 3. Set up environment variables

Create a `.env` file in the project root:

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

### 4. Pull the required models

```bash
ollama pull llama3.1
ollama pull bge-m3
```

### 5. Build the vector database and run

```bash
# Generate embeddings and index data
python cli.py --embed

# Start the API/server
python cli.py --serve
```

---

## ⚙️ Configuration Notes

You can tune the project behaviour with settings in `.env` or `config.py`:

- **`RETRIEVAL_TOP_K`**: Number of chunks to include in the final prompt
- **`SIMILARITY_THRESHOLD`**: Minimum similarity requirement for retrieval
- **`RETRIEVER_BACKEND`**: Switch between `faiss` and `in_memory`
- **`MODEL_NAME`**: LLM to use through Ollama

Higher values for similarity threshold may improve relevance but can reduce context coverage.

---

## 🧪 Example Usage

```python
from process_incoming import get_retriever, create_embedding
from adapters.embedding_provider import EmbeddingProvider
from config import config

embedding_provider = EmbeddingProvider(
    base_url=config.EMBED_URL,
    model_name=config.MODEL_NAME,
    dimension=config.EMBEDDING_DIMENSION,
)

retriever = get_retriever()
query_vec = create_embedding(["How do while loops work in Python?"], embedding_provider)[0]
context_chunks = retriever.retrieve(query_vec, top_k=3)
print(context_chunks)
```

---

## 🧭 Troubleshooting

- **Ollama not found**: install Ollama and ensure it is running locally.
- **Embedding or generation fails**: verify model names and local service availability.
- **No results returned**: check whether the JSON data exists and whether the embedding pipeline has been generated.
- **FAISS index missing**: the project automatically falls back to in-memory retrieval when possible.

---

## 🤝 Contributing

Contributions are welcome. If you want to improve the retrieval quality, prompt design, evaluation process, or overall architecture, feel free to open an issue or submit a pull request.

---

## 📜 License

This project is licensed under the **MIT License**.

---

Made with curiosity and care by **Shayan Bhattacharjee**.
```
