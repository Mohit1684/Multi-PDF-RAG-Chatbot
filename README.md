# 📚 Multi-PDF RAG Chatbot
An intelligent document interaction tool that uses **Retrieval-Augmented Generation (RAG)** to provide accurate answers based *strictly* on the content of uploaded PDF files.

## 🌟 Key Features
* **Multi-Document Support:** Upload and process multiple PDFs simultaneously.
* **Contextual Accuracy:** Uses advanced semantic search to retrieve relevant chunks, ensuring the model doesn't "hallucinate" outside the provided data.
* **Smart Filtering:** Explicitly instructed to refuse answering questions not covered in the uploaded documents.
* **Efficient Retrieval:** Powered by **FAISS** vector store and **sentence-transformers** for high-performance similarity search.

## 🧠 How it Works
1. **Ingestion:** Extracts text from PDFs using `PyPDFLoader`.
2. **Chunking:** Uses `RecursiveCharacterTextSplitter` to create overlapping text segments (1000 characters each).
3. **Embedding:** Converts text chunks into high-dimensional vectors using `all-MiniLM-L6-v2`.
4. **Retrieval:** When a user asks a question, the top 8 most relevant chunks are retrieved.
5. **Synthesis:** **Llama-3.3-70b** (via Groq) synthesizes a final answer based only on those retrieved chunks.

## 🛠️ Tech Stack
* **LLM:** Llama-3.3-70b-versatile (Groq API)
* **Orchestration:** LangChain
* **Vector Store:** FAISS (Facebook AI Similarity Search)
* **Embeddings:** HuggingFace (all-MiniLM-L6-v2)
* **Interface:** Streamlit

## 🚀 Getting Started
1. **Clone the repo:** `git clone <your-repo-url>`
2. **Install dependencies:** `pip install -r requirements.txt`
3. **Configure Environment:** Create a `.env` file and add your `GROQ_API_KEY`.
4. **Run the App:** `streamlit run src/app.py`

<img width="400" height="400" alt="image" src="https://github.com/user-attachments/assets/fdf44dc7-2771-4d44-94a8-db645b5aca27" /> <img width="400" height="400" alt="image" src="https://github.com/user-attachments/assets/8feaffe3-d2b6-4e9b-82e9-2a53511c9dc0" />

