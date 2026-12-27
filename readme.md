# AI Research Assistant

An intelligent document-based question-answering system built using **Retrieval-Augmented Generation (RAG)**. It allows users to upload PDF and TXT documents, ask questions, and receive context-aware answers grounded in the uploaded content.

The system combines semantic search, keyword-based retrieval, rank fusion, reranking, and LLM-based answer generation to improve the relevance and reliability of responses.

## Key Features

- **Document Processing:** Upload and process PDF and TXT files.
- **Text Chunking:** Split documents into smaller, overlapping chunks while preserving metadata.
- **Semantic Search:** Generate embeddings and retrieve relevant chunks using FAISS.
- **Keyword Search:** Use BM25 to retrieve documents based on keyword relevance.
- **Hybrid Retrieval:** Combine FAISS and BM25 results using Reciprocal Rank Fusion (RRF).
- **Reranking:** Reorder retrieved documents based on their relevance to the query.
- **Context Processing:** Select relevant documents and control the context size before generation.
- **RAG-based Answer Generation:** Generate answers using the Groq LLM API with retrieved document context.
- **Conversation Memory:** Maintain previous user questions and assistant responses.
- **Source Metadata:** Preserve document source and page information.
- **RAG Evaluation:** Evaluate retrieval performance, answer correctness, faithfulness, and unsupported-question handling.

## Architecture

```text
             User
              |
       Streamlit Interface
              |
        Document Upload
              |
       PDF / TXT Loader
              |
        Text Chunking
              |
          Embeddings
              |
        FAISS Vector Store
              |
       +------+------+
       |             |
   FAISS Search   BM25 Search
       |             |
       +------+------+
              |
       RRF Fusion
              |
          Reranking
              |
       Context Processing
              |
       Prompt Construction
              |
        Groq LLM
              |
       Generated Answer
              |
      Conversation Memory
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| LLM Integration | LangChain |
| LLM Provider | Groq |
| Embeddings | Sentence Transformers |
| Vector Database | FAISS |
| Keyword Retrieval | BM25 |
| Hybrid Retrieval | Reciprocal Rank Fusion |
| Reranking | Custom relevance-based reranker |
| Document Processing | PyMuPDF |
| Evaluation | Retrieval metrics and NLI |
| Environment Management | Python Virtual Environment |

## Project Structure

```text
AI_research_assistant/
│
├── app/
│   ├── main.py
│   ├── loader.py
│   ├── chunker.py
│   ├── embedder.py
│   ├── vectorstore.py
│   ├── rag.py
│   ├── bm25_retriever.py
│   ├── rrf.py
│   ├── reranker.py
│   ├── compressor.py
│   ├── memory.py
│   ├── evidence_selector.py
│   ├── nli_faithfulness.py
│   └── evaluation.py
│
├── data/
│   ├── uploads/
│   └── chat_history.json
│
├── models/
│
├── tests/
│
├── .env
├── .gitignore
├── requirements.txt
└── README.md
```

*The structure above describes the main project modules; adjust filenames if your actual folder structure differs.*

## Installation and Setup

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd AI_research_assistant
```

### 2. Create a virtual environment

```bash
python -m venv rag_env
```

### 3. Activate the environment

**Windows PowerShell:**

```powershell
.\rag_env\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Keep your API key private. Never commit `.env` to GitHub.

## Run the Application

Start the Streamlit application:

```bash
streamlit run app/main.py
```

Then open the local URL displayed in your terminal.

## How It Works

1. Upload a PDF or TXT document.
2. The loader extracts the document text and metadata.
3. The chunker divides the text into manageable overlapping sections.
4. The embedding model converts chunks into vector representations.
5. FAISS performs semantic similarity search.
6. BM25 performs keyword-based retrieval.
7. Reciprocal Rank Fusion combines both retrieval result lists.
8. The reranker prioritizes the most relevant chunks.
9. Context processing prepares the selected chunks for the LLM.
10. Groq generates an answer using the retrieved context.
11. Conversation memory maintains previous interactions.

## RAG Evaluation

The evaluation module is designed to assess different parts of the RAG pipeline.

| Metric | Purpose |
|---|---|
| Hit@K | Checks whether a relevant document appears in the top K results. |
| Recall@K | Measures how many relevant documents are retrieved. |
| MRR@K | Measures the ranking position of the first relevant result. |
| Answer Correctness | Compares generated answers against expected answers. |
| NLI Faithfulness | Checks whether generated claims are supported by retrieved evidence. |
| Unsupported Question Handling | Checks whether the system handles questions outside the document's scope. |

Run evaluation using:

```bash
python -m app.evaluation
```

**Evaluation note:** Retrieval metrics require appropriate expected page labels. Answer-generation and faithfulness results should be reported only for successfully completed test cases.

## Future Improvements

- Advanced query rewriting and multi-query retrieval.
- Improved cross-encoder reranking.
- More robust context compression.
- Better source citations in generated answers.
- Persistent vector database storage.
- Expanded evaluation datasets.
- Improved hallucination detection.
- Deployment with a production-ready interface.

## Project Objective

The objective is to build a reliable document intelligence system that combines hybrid retrieval and large language models to make information extraction and document-based question answering more efficient.

## Author

**Developed as an AI/ML and Generative AI portfolio project.**
