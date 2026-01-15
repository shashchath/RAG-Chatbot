from openai import AzureOpenAI
import os
from dotenv import load_dotenv

load_dotenv()

client = AzureOpenAI(
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_version="2025-01-01-preview",
    api_key=os.getenv("AZURE_OPENAI_API_KEY")
)
from langchain_openai import AzureOpenAIEmbeddings

embeddings = AzureOpenAIEmbeddings(
    azure_deployment="text-embedding-3-large",
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT")
)

import PyPDF2
from PyPDF2 import PdfReader

def load_pdf(file_path):
    with open(file_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        text = ""
        for page in reader.pages:
            text += page.extract_text()
        return text
def chunk_text(text, chunk_size=1000, chunk_overlap=200):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += (chunk_size - chunk_overlap)
    return chunks
from langchain.vectorstores import Chroma

def create_vector_db(texts, embeddings, persist_directory="chroma_db"):
    vectordb = Chroma.from_texts(texts, embeddings, persist_directory=persist_directory)
    vectordb.persist()
    return vectordb
def hybrid_search(query, vectordb, keyword=None, k=10):
    semantic_results = vectordb.similarity_search_with_score(query, k=k)

    if keyword:
        return [doc for doc, score in semantic_results if keyword.lower() in doc.page_content.lower()]
    else:
        return [doc for doc, _ in semantic_results]
def generate_response(prompt, model="gpt-4o", temperature=0.7, max_tokens=1000):
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"[Error] {e}"