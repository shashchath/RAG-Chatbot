import streamlit as st
import os
import tempfile
from AI_run1 import (
    load_pdf,
    chunk_text,
    create_vector_db,
    hybrid_search,
    generate_response,
    embeddings
)
st.set_page_config(page_title="Document Q&A", layout="centered")
st.title("📄 Chat With Your Document")
if "vectordb" not in st.session_state:
    st.session_state.vectordb = None

if "document_text" not in st.session_state:
    st.session_state.document_text = ""
uploaded_file = st.file_uploader("Upload a document", type=["pdf"])

if uploaded_file:
    # Save to a temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        file_path = tmp_file.name

    # Load file based on type
    ext = os.path.splitext(uploaded_file.name)[1].lower()
    if ext == ".pdf":
        text = load_pdf(file_path)
    elif ext == ".docx":
        text = load_docx(file_path)
    elif ext in [".png", ".jpg", ".jpeg"]:
        text = load_image(file_path)
    else:
        st.error("Unsupported file format.")
        text = ""

    # Process document
    if text:
        st.session_state.document_text = text
        chunks = chunk_text(text)
        vectordb = create_vector_db(chunks, embeddings)
        st.session_state.vectordb = vectordb
        st.success("✅ Document processed and embedded!")
if st.session_state.vectordb:
    user_query = st.text_input("💬 Ask a question about the document:")

    if user_query:
        with st.spinner("Generating response..."):
            context = hybrid_search(user_query, st.session_state.vectordb)
            prompt = f"""You are a helpful AI assistant. Answer the user's question based on the provided document context. Be concise and accurate.

Context from the document:
{context}

User Question: {user_query}"""
            answer = generate_response(prompt)
            st.write(context)
            st.markdown("### 🧠 Response")
            st.write(answer)

else:
    st.info("👆 Please upload and process a document to start asking questions.")