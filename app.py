import streamlit as st
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List

# --- 1. Load and Process Data (Cached for efficiency) ---
# We define the documents and the core functions based on your notebook
# @st.cache_resource tells Streamlit to run this function only once.
@st.cache_resource
def load_and_index_documents():
    """Loads documents, creates embeddings, and builds the FAISS index."""
    
    # Documents from your example2.ipynb
    documents = [
        "Python is a programming language known for its simplicity and readability.",
        "Streamlit is an open-source Python library that makes it easy to build web apps for data science.",
        "Retrieval-Augmented Generation (RAG) helps language models give more accurate answers using external knowledge.",
        "FAISS is a library for efficient similarity search and clustering of dense vectors.",
        "A vector store is a system that stores vector embeddings so that similar items can be quickly found."
    ] #

    # Initialize the model (using a common small, fast model for demonstration)
    # The actual model used in your notebook is not explicitly named, so we choose a placeholder.
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Create embeddings
    embeddings = model.encode(documents, convert_to_numpy=True).astype('float32')

    # Build FAISS index
    d = embeddings.shape[1] # Dimension of the embedding vectors
    index = faiss.IndexFlatL2(d) # Using L2 (Euclidean) distance
    index.add(embeddings)

    return model, index, documents

# Load the resources globally
model, index, documents = load_and_index_documents()

# --- 2. Retrieval Logic ---
# This adapts your 'retrieve_top_k' and embedding logic
def retrieve_documents(query: str, k: int = 2) -> List[str]:
    """Performs semantic search on the FAISS index."""
    if not query:
        return []

    # Embed the query
    query_embedding = model.encode(query, convert_to_numpy=True).astype('float32').reshape(1, -1)
    
    # Perform the search
    # D = distances, I = indices of the top k documents
    D, I = index.search(query_embedding, k)
    
    # Retrieve the document texts using the indices
    retrieved_docs = [documents[i] for i in I[0]]
    
    return retrieved_docs

# --- 3. Streamlit Frontend UI ---

st.set_page_config(page_title="Semantic Document Search", layout="wide")
st.title("📄 Semantic Search Engine with Streamlit")

st.markdown("""
Enter your query below to search for the most relevant documents in the knowledge base.
This demonstrates the retrieval step of your RAG pipeline.
""")

# Input for the user's query
query = st.text_input(
    "Search Query:",
    placeholder="e.g., What is Streamlit used for?",
    key="search_query"
)

# A simple button to trigger the search
if st.button("Search Documents") or query:
    if query:
        # Show a spinner while processing
        with st.spinner("Searching for relevant documents..."):
            # Call the retrieval function
            top_k = st.sidebar.slider("Number of documents to retrieve (k)", 1, len(documents), 2)
            retrieved_docs = retrieve_documents(query, k=top_k)

        st.subheader(f"Top {len(retrieved_docs)} Related Documents Found")

        if retrieved_docs:
            # Display each retrieved document
            for i, doc_content in enumerate(retrieved_docs):
                st.info(f"**Document {i+1}**")
                st.markdown(doc_content)
                st.divider()
        else:
            st.warning("No documents found for your query.")
    else:
        st.warning("Please enter a search query.")

st.markdown("---")
st.caption(f"Knowledge Base Size: {len(documents)} documents.")