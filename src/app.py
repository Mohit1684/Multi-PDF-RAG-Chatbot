import streamlit as st
from dotenv import load_dotenv
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

# Load environment variables from .env file
load_dotenv()

# --- Configuration ---
# Get Groq API key from environment variables
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    st.error("GROQ_API_KEY not found in environment variables. Please set it in the .env file.")
    st.stop()

# Initialize the Groq LLM
llm = ChatGroq(groq_api_key=GROQ_API_KEY, model_name="llama-3.3-70b-versatile") # You can try other models like "mixtral-8x7b-32768"

# Define the embedding model (free and runs locally)
embedding_model_name = "sentence-transformers/all-MiniLM-L6-v2"
embeddings = HuggingFaceEmbeddings(model_name=embedding_model_name)

# --- Functions ---

@st.cache_resource # Cache the vector store to avoid reprocessing PDFs on every interaction
def process_pdfs(pdf_files):
    """
    Loads, splits, embeds, and stores the content from multiple PDFs in a single FAISS vector store.
    Adds metadata to each chunk to indicate its original source file.
    """
    all_documents = []
    temp_dir = "temp_pdfs"
    os.makedirs(temp_dir, exist_ok=True)

    for pdf_file in pdf_files:
        file_path = os.path.join(temp_dir, pdf_file.name)
        with open(file_path, "wb") as f:
            f.write(pdf_file.getbuffer())

        # Load the PDF
        loader = PyPDFLoader(file_path)
        documents = loader.load()

        # Add source metadata to each document
        for doc in documents:
            doc.metadata["source"] = pdf_file.name
        all_documents.extend(documents)

    # Split the combined documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts = text_splitter.split_documents(all_documents)

    # Create embeddings and build the FAISS vector store
    # This might take a moment depending on the total size of all PDFs
    vector_store = FAISS.from_documents(texts, embeddings)

    # Clean up temporary files
    for file_name in os.listdir(temp_dir):
        os.remove(os.path.join(temp_dir, file_name))
    os.rmdir(temp_dir)

    return vector_store

def get_rag_chain(vector_store):
    """
    Creates a RAG chain using the provided vector store and LLM.
    """
    # Define the prompt template for the LLM
    # Adjusted prompt for more general synthesis and context adherence
    prompt = ChatPromptTemplate.from_template("""
    You are a helpful assistant that provides answers based *only* on the provided context.
    Carefully read the context and the user's question.
    If the question requires synthesizing information (e.g., summarization, comparison), extract and combine relevant details from the context to form a comprehensive answer.
    If the information needed to answer the question is not present in the provided context, clearly state that you don't have enough information. Do not invent answers.

    Context: {context}
    Question: {input}
    """)

    # Create a document combining chain (stuffing all retrieved documents into the prompt)
    document_chain = create_stuff_documents_chain(llm, prompt)

    # Create a retriever from the FAISS vector store
    # Increased 'k' to retrieve more documents for better summarization
    retriever = vector_store.as_retriever(search_kwargs={"k": 8}) # Increased from default (usually 4)

    # Create the retrieval chain
    # This chain first retrieves documents, then passes them to the document_chain
    retrieval_chain = create_retrieval_chain(retriever, document_chain)

    return retrieval_chain

# --- Streamlit UI ---
st.set_page_config(page_title="Multi-PDF RAG Chatbot", layout="centered")
st.title("📚 Multi-PDF RAG Chatbot")
st.markdown("Upload multiple PDFs and ask questions about their combined content. I'll try to answer based *only* on the uploaded documents!")

# Initialize session state variables
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None
if "current_question" not in st.session_state:
    st.session_state.current_question = ""
if "current_answer" not in st.session_state:
    st.session_state.current_answer = ""
if "uploaded_file_names" not in st.session_state:
    st.session_state.uploaded_file_names = []

# PDF Upload Section
st.header("1. Upload your PDFs")
uploaded_files = st.file_uploader("Choose PDF files", type="pdf", accept_multiple_files=True)

if uploaded_files:
    current_file_names = sorted([f.name for f in uploaded_files])
    if current_file_names != sorted(st.session_state.uploaded_file_names):
        st.session_state.uploaded_file_names = current_file_names
        with st.spinner("Processing PDFs... This might take a moment for large files or many files."):
            st.session_state.vector_store = process_pdfs(uploaded_files)
            st.session_state.rag_chain = get_rag_chain(st.session_state.vector_store)
        st.success(f"Processed {len(uploaded_files)} PDF(s) successfully! You can now ask questions.")
        st.info("The model will answer based on the combined knowledge of all uploaded PDFs. It will not inherently tell you which specific PDF the answer came from.")
    else:
        st.info(f"Using previously processed {len(uploaded_files)} PDF(s).")
else:
    st.session_state.vector_store = None
    st.session_state.rag_chain = None
    st.session_state.uploaded_file_names = []
    st.info("Please upload one or more PDFs to get started.")


# Chat Section
st.header("2. Ask a question")

if st.session_state.vector_store:
    user_question = st.text_input("Your question:", placeholder="e.g., What is the main topic across these documents?", key="user_question_input")

    if st.button("Get Answer"):
        if user_question:
            st.session_state.current_question = user_question
            with st.spinner("Thinking..."):
                try:
                    response = st.session_state.rag_chain.invoke({"input": user_question})
                    st.session_state.current_answer = response["answer"]
                except Exception as e:
                    st.error(f"An error occurred: {e}")
                    st.session_state.current_answer = "Sorry, I couldn't process your request. Please try again."
        else:
            st.warning("Please enter a question.")
else:
    st.info("Upload PDFs first to enable the chat functionality.")

# Display Current Question and Answer
if st.session_state.current_question:
    st.header("3. Current Question & Answer")
    st.markdown(f"**You:** {st.session_state.current_question}")
    st.markdown(f"**Bot:** {st.session_state.current_answer}")


# Optional: Clear chat history and uploaded PDF
st.sidebar.header("Options")
if st.sidebar.button("Clear Current Q&A and Reset PDFs"):
    st.session_state.vector_store = None
    st.session_state.rag_chain = None
    st.session_state.current_question = ""
    st.session_state.current_answer = ""
    st.session_state.uploaded_file_names = []
    st.rerun()
    st.success("Current Q&A cleared and PDFs reset.")
