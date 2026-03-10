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
├── json/                     # Lecture transcripts split into chunks
│   ├── lecture_1.json
│   ├── lecture_2.json
│
├── build_embeddings.py       # Generates embeddings from lecture chunks
├── rag_inference.py          # Main question-answer pipeline
│
├── embeddings.joblib         # Stored embedding database
├── response.txt              # Last generated response
│
├── requirements.txt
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

Place your lecture chunk files inside the `json/` folder.

Example JSON structure:

```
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

Run the embedding pipeline:

```
python build_embeddings.py
```

This step will:

• read all lecture JSON files  
• generate embeddings for each chunk  
• store them in `embeddings.joblib`

---

## Step 3 — Start the Teaching Assistant

Run the inference script:

```
python rag_inference.py
```

You will see a prompt like:

```
Ask a Question:
```

Example question:

```
Ask a Question: What is a while loop?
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

