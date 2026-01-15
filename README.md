# RAG-Chatbot

A Retrieval-Augmented Generation (RAG) chatbot application that enables you to upload documents and ask questions about their content. This project leverages Azure OpenAI, LangChain, and Streamlit to provide an interactive document Q&A experience.
## Project Context

This project was developed by following an internal tutorial during my internship and was extended and refined independently to deepen my understanding of retrieval-augmented generation systems.
## Features

- **Document Upload**: Support for PDF files and multiple file formats
- **Smart Text Processing**: Automatic chunking of documents with overlap for context preservation
- **Vector Database**: Uses Chroma for efficient semantic search on document embeddings
- **Hybrid Search**: Combines semantic search with keyword filtering for accurate retrieval
- **Azure OpenAI Integration**: Powers responses using GPT-4o model
- **Interactive Web Interface**: Clean Streamlit UI for easy document interaction
- **Session State Management**: Persistent document processing within a session
- **Conversation History**: Track all Q&A exchanges within a session with clear history option
- **Light/Dark Mode**: Toggle between light and dark themes for comfortable viewing

## Requirements

- Python 3.8+
- OpenAI API key (Azure OpenAI)
- Required Python packages (see Installation)

## Installation

1. Clone the repository:
```bash
git clone https://github.com/shashchath/RAG-Chatbot.git
cd RAG-Chatbot
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up environment variables:
Create a `.env` file in the project root with your Azure OpenAI credentials:
```
AZURE_OPENAI_API_KEY=your_api_key_here
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com
```

## Project Structure

```
RAG-Chatbot/
├── AI_run1.py          # Core RAG logic (PDF loading, chunking, embedding, search)
├── AI_web1.py          # Streamlit web interface
└── README.md           # This file
```

## Core Components

### AI_run1.py
Implements the RAG pipeline with the following functions:

- **`load_pdf(file_path)`**: Extracts text from PDF documents
- **`chunk_text(text, chunk_size=1000, chunk_overlap=200)`**: Splits text into overlapping chunks for better context
- **`create_vector_db(texts, embeddings, persist_directory)`**: Creates and persists a Chroma vector database
- **`hybrid_search(query, vectordb, keyword=None, k=10)`**: Performs semantic search with optional keyword filtering
- **`generate_response(prompt, model="gpt-4o")`**: Generates AI responses using Azure OpenAI

### AI_web1.py
Provides a user-friendly Streamlit interface featuring:

- Document upload functionality
- Real-time document processing
- Interactive question-answering interface
- Response generation with source context
- Session state management for multi-turn conversations
- **Conversation History**: View all past Q&A exchanges with ability to clear history
- **Theme Selector**: Switch between light and dark modes via sidebar

## Usage

1. Start the Streamlit application:
```bash
streamlit run AI_web1.py
```

2. Open your browser to the provided URL (usually `http://localhost:8501`)

3. Upload a PDF document

4. Ask questions about the document content

5. Get answers powered by GPT-4o with context from the document

## Configuration

Update the following in `AI_run1.py` to match your Azure OpenAI setup:

```python
client = AzureOpenAI(
    azure_endpoint="your_endpoint",
    api_version="2025-01-01-preview",
    api_key="your_api_key"
)

embeddings = AzureOpenAIEmbeddings(
    azure_deployment="text-embedding-3-large",
    api_key="your_api_key",
    azure_endpoint="your_endpoint"
)
```

**Important**: Never commit API keys to version control. Use environment variables or `.env` files instead.

## 🎯 New Features

### Conversation History
- All Q&A exchanges are automatically saved during your session
- View your complete conversation in the "Conversation History" section below the chat input
- Clear button to reset history and start fresh
- Exchanges are numbered for easy reference

### Theme Customization
- Toggle between **Light Mode** and **Dark Mode** using the theme selector in the sidebar
- Theme preference persists within your session
- Choose the mode that works best for your environment

## 🔧 Customization
### Customize System Prompt
The system prompt determines how the AI responds to queries. To customize it, edit the `prompt` variable in [AI_web1.py](AI_web1.py#L50):

```python
prompt = f"""You are a helpful AI assistant. Answer the user's question based on the provided document context. Be concise and accurate.

Context from the document:
{context}

User Question: {user_query}"""
```

You can modify the instructions to match your use case. For example:
- For FAQ categorization: Add category definitions and instructions
- For technical documentation: Add specific formatting requirements
- For legal documents: Add compliance or precision instructions
### Adjust Chunk Size
Modify the chunk parameters in the RAG pipeline:
```python
chunks = chunk_text(text, chunk_size=1500, chunk_overlap=300)
```

### Change Search Results
Adjust the number of retrieved documents:
```python
results = hybrid_search(query, vectordb, k=20)
```

### Use Different Models
Change the deployment model in `generate_response()`:
```python
generate_response(prompt, model="gpt-4-turbo")
```

## Dependencies

- `openai` - Azure OpenAI client
- `langchain-openai` - LangChain OpenAI integration
- `langchain` - LangChain framework
- `chromadb` - Vector database
- `streamlit` - Web framework
- `PyPDF2` - PDF processing

## Troubleshooting

**Issue**: "API key not found"
- Ensure your Azure OpenAI credentials are properly set in `AI_run1.py` or environment variables

**Issue**: "PDF extraction fails"
- Verify the PDF file is not corrupted and is readable by PyPDF2

**Issue**: "Slow response times"
- Reduce chunk size or increase overlap for faster retrieval
- Consider using a smaller `k` value in similarity search
