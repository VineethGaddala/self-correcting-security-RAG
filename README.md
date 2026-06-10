# Self-Correcting Security RAG

## Overview
A LangGraph-based autonomous, self-correcting Retrieval-Augmented Generation (RAG) system. Standard RAG systems often fail to answer queries about brand-new security exploits because local vector databases lack real-time data. This project solves that by implementing an intelligent security router that detects data gaps and pivots to a live web-search tool (Tavily) to fetch fresh CVE patch notes or breaking threats, while relying on a local ChromaDB vector store for historical CVEs and internal company policies.

## Features
- **Smart Query Routing**: Uses a Large Language Model (Groq Llama-3.3-70b) to decide whether a query should be handled by local RAG (for historical data up to 2025 or internal policies) or Tavily web search (for recent 2026+ CVEs and breaking news).
- **Self-Correcting Mechanism**: Evaluates the relevance of retrieved documents using a dedicated relevance grader. If local retrieval fails to find useful information, it automatically falls back to the web search.
- **Advanced Retrieval**: Utilizes a combination of Dense Retrieval (Sentence Transformers / ChromaDB) and Cross-Encoder Re-ranking to ensure high-quality, highly relevant context for the generation phase.
- **Multi-Format Document Support**: Built-in document loaders support PDF, Text, CSV, Markdown, Word, and JSON files.

## System Architecture

```mermaid
graph TD
    A[START] --> B[Query Checker]
    B -- route_to_rag --> C[Local RAG Search]
    B -- route_to_tavily --> D[Fallback Tavily Search]
    C --> E[Relevance Grader]
    D --> E
    E -- route_to_generator --> F[Final Generator]
    E -- route_to_tavily --> D
    E -- route_to_end --> G[END]
    F --> G
```

## Quick Start / Setup Guide

### 1. Clone the repository
```bash
git clone <repository_url>
cd self-correcting_RAG
```

### 2. Install dependencies
Ensure you have Python 3.9+ installed, then install the required packages.
*(Note: You will need dependencies like `langgraph`, `langchain`, `langchain-groq`, `langchain-tavily`, `chromadb`, `sentence-transformers`, `python-dotenv`, etc.)*
```bash
pip install -r requirements.txt
```

### 3. Environment Variables
Create a `.env` file in the root directory and add the following keys for Groq and Tavily APIs:
```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
```

### 4. Build the Vector Store
Place your target document files (PDFs, Markdown, TXT, etc.) into the `data/` directory. Then, execute the build script to populate the local ChromaDB store:
```bash
python src/RAG/build_RAG.py
```

### 5. Run the Application
You can test the self-correcting RAG pipeline by running the `graph_invoke.py` script. Edit the query inside the script to test internal vs. external data routing:
```bash
python src/graph_invoke.py
```
