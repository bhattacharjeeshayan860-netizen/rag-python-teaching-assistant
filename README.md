[readme.md](https://github.com/user-attachments/files/25878071/readme.md)
# RAG Python Teaching Assistant

A **Retrieval-Augmented Generation (RAG) AI Teaching Assistant** that answers Python programming questions using lecture transcripts as the only source of truth.

This project demonstrates how to build a **fully local AI system** using embeddings, semantic search, and a Large Language Model. The assistant retrieves the most relevant lecture segments and generates beginner‑friendly explanations grounded strictly in the course material.

---

# Project Highlights

• Fully **local AI pipeline** (no external APIs required)  
• Uses **semantic search with embeddings** for accurate retrieval  
• Generates **grounded explanations** to reduce hallucinations  
• References **lecture title and timestamps**  
• Simple architecture ideal for learning **RAG systems**  

---

# System Architecture

The assistant follows a standard **Retrieval‑Augmented Generation pipeline**:

```
User Question
      │
      ▼
Embedding Model (bge-m3)
      │
      ▼
Cosine Similarity Search
      │
      ▼
Top K Lecture Chunks
      │
      ▼
Prompt Construction
      │
      ▼
LLM Generation (Llama 3.1)
      │
      ▼
Grounded Answer
```

---

# Project Structure

```
rag-python-teaching-assistant
│
├── adapters/                # LLM and Embedding providers
├── audios/                  # Transcribed audio files
├── json/                    # Lecture transcripts (JSON)
├── logs/                    # Application logs
├── videos/                  # Source video files
├── tests/                   # Test suite
├── app.py                   # FastAPI server
├── cli.py                   # CLI entry point
├── config.py                # Configuration management
├── embedding_pipeline.py    # Embedding generation pipeline
├── mp3_to_json.py           # Audio to JSON transcription
├── process_incoming.py     # Processing directory watcher/worker
├── process_videos_to_mp3.py # Video to Audio conversion
├── requirements.txt         # Project dependencies
└── README.md
```

---

# How the System Works

## 1. Lecture Chunking

Lecture transcripts are divided into smaller **semantic chunks** containing:

• lecture title  
• video number  
• text segment  
• start timestamp  
• end timestamp  

Chunking improves retrieval accuracy by allowing the system to search at a finer granularity.

---

## 2. Embedding Generation

Each chunk is converted into a **vector representation** using the `bge-m3` embedding model.

These embeddings capture semantic meaning, enabling similarity search.

All embeddings are stored locally in:

```
embeddings.joblib
```

---

## FAISS-based Retrieval (Optional)

For faster similarity search, you can enable the FAISS backend.

1. **Configure**: Set `RETRIEVER_BACKEND=faiss` in your `.env` file.
2. **Build**: Run the embedding pipeline:
   ```bash
   python cli.py --embed
   ```
   This generates both the `.joblib` fallback and the FAISS index files.
3. **Run**: Start the system as usual.

If FAISS files are missing or corrupt, the system will automatically fall back to in-memory retrieval.

---

## 3. Question Processing

When a user asks a question:

1. The question is embedded using the same embedding model
2. Cosine similarity is calculated between the question and all lecture chunks
3. The top **K most relevant chunks** are retrieved

---

## 4. Context Construction

The retrieved lecture chunks are formatted and injected into the prompt.

Example context provided to the model:

```
Lecture: While Loops in Python (Video 4)
Timestamp: 02:10 - 03:05
Content: A while loop repeatedly executes a block of code as long as the condition remains true...
```

---

## 5. Answer Generation

The prompt and context are sent to the LLM with strict rules:

• Use only lecture information  
• Do not invent knowledge  
• Provide beginner‑friendly explanations  

The response includes:

• Lecture title  
• Video number  
• Relevant timestamp  
• Clear explanation  

---

# Prerequisites

Before running the project, ensure you have:

• Python 3.9+  
• Ollama installed  
• Basic Python knowledge

Install Ollama:

https://ollama.com

---

# Installation

## 1. Clone the Repository

```
git clone https://github.com/yourusername/rag-python-teaching-assistant.git
cd rag-python-teaching-assistant
```

---

## 2. Install Python Dependencies

```
pip install -r requirements.txt
```

---

## 3. Download Required Models

Pull the models using Ollama:

```
ollama pull llama3.1:8b
ollama pull bge-m3
```

---

# Usage Guide

## Step 1 — Prepare Lecture Data

Place your lecture chunk files inside the `json/` folder, or use the CLI to process videos/audio.

Example JSON structure:

```json
{
  "title": "While Loops in Python",
  "number": 4,
  "chunks": [
    {
      "text": "A while loop repeats code while a condition is true",
      "start": 130,
      "end": 185
    }
  ]
}
```

---

## Step 2 — Build the Embedding Database

Run the embedding pipeline via the CLI:

```bash
python cli.py --embed
```

This step will:

• Read all lecture JSON files from the configured directory  
• Generate embeddings for each chunk  
• Store them in the configured embeddings file (e.g., `embeddings.joblib`)

---

## Step 3 — Start the Teaching Assistant

You can start the FastAPI server via the CLI:

```bash
python cli.py --serve
```

Alternatively, you can run the server directly:
```bash
uvicorn app:app --reload
```

---

## Example Output

```
Lecture: While Loops in Python (Video 4)
Timestamp: 02:10 - 03:05

Explanation:
A while loop repeatedly executes a block of code as long as the specified condition remains true. It is useful when the number of iterations is not known beforehand.
```

---

# Technologies Used

• Python  
• Ollama  
• Llama 3.1  
• bge-m3 Embeddings  
• NumPy  
• Pandas  
• Scikit‑learn

---

# Future Improvements

Potential upgrades for production systems:

• FAISS or vector databases for faster search  
• Streaming responses  
• Web interface (FastAPI / Streamlit)  
• Support for multiple courses  
• Evaluation metrics for RAG systems

---

# Learning Objectives

This project demonstrates core concepts behind modern AI applications:

• Retrieval‑Augmented Generation (RAG)
• Semantic search
• Vector embeddings
• Prompt engineering
• Local LLM deployment

---

# Author

**Shayan**  
AI / Machine Learning Enthusiast

Building practical AI systems using Python and local LLMs.

---

# License

MIT License

