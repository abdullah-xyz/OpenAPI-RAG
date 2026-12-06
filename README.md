# OpenAPI RAG

A RAG-based chatbot that lets you interact with OpenAPI specifications using natural language.

Upload an OpenAPI/Swagger specification (JSON or YAML), or provide a URL, and ask questions about endpoints, parameters, request bodies, schemas, and API workflows.

## Features

- Load OpenAPI specifications from a URL or local file.
- Support for OpenAPI 3 and Swagger 2.
- Endpoint-based document chunking.
- Optional schema indexing.
- Hybrid search using dense retrieval and BM25.
- Persistent embedding cache using ChromaDB.

## Tech Stack

- Python (built with 3.10.22)
- Streamlit
- Sentence Transformers
- ChromaDB
- Groq API

## Getting Started

### 1. Clone the repository

```bash
git clone <repository-url>
cd <repository-directory>
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. (Optional) Configure environment variables

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key
```

### 4. Run the application

```bash
streamlit run app.py
```

## Screenshots

![Screenshot](./images/1.png)
![Screenshot](./images/2.png)
