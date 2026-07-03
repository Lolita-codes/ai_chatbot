# 📄 AI Chatbot (RAG Pipeline)

A full-stack AI document assistant built with **Python**, **Streamlit**, and **LangChain**. This application allows users to upload any PDF document and instantly interact with it using a Retrieval-Augmented Generation (RAG) pipeline powered by **Cohere's** latest Large Language Models.

## ✨ Key Features
* 📁 **Dynamic Document Uploads:** Upload any PDF to generate an ephemeral, session-specific vector database.
* 🧠 **Advanced RAG Architecture:** Utilizes LangChain, `TokenTextSplitter`, and `ChromaDB` to chunk, embed, and retrieve the most relevant context for user queries.
* ⚡ **Powered by Cohere:** Uses `embed-multilingual-v3.0` for highly accurate vector embeddings and `command-r-plus-08-2024` for intelligent, context-aware answer generation.
* 🧹 **Optimized Memory:** Uses `tempfile` processing and Streamlit `session_state` to ensure fast load times and clean server architecture.

## 🛠️ Tech Stack
* **Frontend:** Streamlit
* **Orchestration:** LangChain
* **LLM & Embeddings:** Cohere API
* **Vector Database:** Chroma
* **Document Parsing:** PyPDFLoader

## 🚀 How It Works (The RAG Pipeline)
1. **Ingestion:** The uploaded PDF is saved temporarily and parsed.
2. **Chunking & Embedding:** The text is split into manageable 300-token chunks and converted into mathematical vectors using Cohere's embedding model.
3. **Retrieval:** When a user asks a question, ChromaDB searches for the top 3 most relevant text chunks using Maximal Marginal Relevance (MMR).
4. **Generation:** The retrieved context is securely passed to Cohere's `Command-R-Plus` model, which synthesizes a precise, grounded answer.
