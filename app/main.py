
import os
import traceback

import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq

from app.loader import load_document
from app.chunker import split_documents
from app.embedder import create_embedding_model
from app.vectorstore import create_vector_store
from app.rag import create_rag_chain
from app.reranker import rerank_documents
from app.bm25 import create_bm25_index, bm25_search
from app.rrf import reciprocal_rank_fusion
from app.memory import ConversationMemory
from app.compressor import compress_documents


# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv()

MODEL_NAME = "openai/gpt-oss-20b"

RETRIEVAL_K = 5
RERANK_TOP_K = 3

MAX_CONTEXT_CHARS = 2500
MAX_HISTORY_MESSAGES = 2

USE_LLM_COMPRESSION = False


# ============================================================
# API KEY
# ============================================================

groq_api_key = None

try:
    groq_api_key = st.secrets.get("GROQ_API_KEY")
except Exception:
    pass

if not groq_api_key:
    groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    st.error(
        "GROQ_API_KEY is not configured. "
        "Add it to your .env file or Streamlit Cloud Secrets."
    )
    st.stop()


# ============================================================
# CREATE LLM
# ============================================================

try:
    llm = ChatGroq(
        model=MODEL_NAME,
        temperature=0,
        api_key=groq_api_key,
        max_tokens=1024
    )

    print("Groq LLM initialized successfully.")

except Exception as e:
    st.error("Failed to initialize Groq LLM.")
    st.exception(e)
    st.stop()


# ============================================================
# SESSION STATE INITIALIZATION
# ============================================================

def initialize_session_state():

    if "memory" not in st.session_state:
        st.session_state.memory = ConversationMemory()

    if "documents" not in st.session_state:
        st.session_state.documents = []

    if "chunks" not in st.session_state:
        st.session_state.chunks = []

    if "bm25" not in st.session_state:
        st.session_state.bm25 = None

    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None

    if "embedding_model" not in st.session_state:
        st.session_state.embedding_model = create_embedding_model()

    if "rag_chain" not in st.session_state:
        st.session_state.rag_chain = create_rag_chain(llm)


# ============================================================
# INITIALIZE PIPELINE
# ============================================================

def initialize_pipeline(file_paths):

    initialize_session_state()

    print("\n==============================")
    print("INITIALIZING RAG PIPELINE")
    print("==============================")

    loaded_documents = []

    for file_path in file_paths:

        print(f"\nLoading: {file_path}")

        loaded_docs = load_document(file_path)

        loaded_documents.extend(loaded_docs)

    if not loaded_documents:
        raise ValueError("No readable documents were loaded.")

    print("Loaded documents:", len(loaded_documents))

    # CHUNK DOCUMENTS
    created_chunks = split_documents(loaded_documents)

    if not created_chunks:
        raise ValueError("No chunks were created.")

    print("Created chunks:", len(created_chunks))

    # CREATE BM25
    created_bm25 = create_bm25_index(created_chunks)

    print("BM25 index created.")

    # CREATE FAISS
    created_vector_store = create_vector_store(
        created_chunks,
        st.session_state.embedding_model
    )

    if created_vector_store is None:
        raise ValueError("FAISS vector store creation failed.")

    print("FAISS vector store created.")

    # SAVE IN SESSION STATE
    st.session_state.documents = loaded_documents
    st.session_state.chunks = created_chunks
    st.session_state.bm25 = created_bm25
    st.session_state.vector_store = created_vector_store

    print("\n==============================")
    print("PIPELINE READY")
    print("==============================\n")

    return len(loaded_documents), len(created_chunks)


# ============================================================
# PIPELINE STATUS
# ============================================================

def pipeline_ready():

    initialize_session_state()

    return (
        len(st.session_state.get("chunks", [])) > 0
        and st.session_state.get("bm25") is not None
        and st.session_state.get("vector_store") is not None
        and st.session_state.get("rag_chain") is not None
    )


# ============================================================
# BUILD CONTEXT
# ============================================================

def build_context(retrieved_documents):

    context_parts = []
    total_chars = 0

    for document in retrieved_documents:

        content = document.page_content.strip()

        if not content:
            continue

        remaining = MAX_CONTEXT_CHARS - total_chars

        if remaining <= 0:
            break

        content = content[:remaining]

        context_parts.append(content)

        total_chars += len(content)

    context = "\n\n".join(context_parts)

    print("Final context characters:", len(context))

    return context


# ============================================================
# RUN RAG
# ============================================================

def run_rag(question):

    initialize_session_state()

    if not question or not question.strip():

        return (
            "Please enter a valid question.",
            [],
            ""
        )

    if not pipeline_ready():

        return (
            "Please upload and index a document first.",
            [],
            ""
        )

    question = question.strip()

    print("\n===================================")
    print("QUESTION")
    print(question)
    print("===================================")

    try:

        # ====================================================
        # CONVERSATION HISTORY
        # ====================================================

        current_memory = st.session_state.memory

        chat_history = current_memory.get_history()[
            -MAX_HISTORY_MESSAGES:
        ]

        # ====================================================
        # QUERY PROCESSING
        # ====================================================

        transformed_query = question

        queries = [question]

        print("Using original query:", transformed_query)

        # ====================================================
        # HYBRID RETRIEVAL
        # ====================================================

        vector_results = []
        bm25_results = []

        for query in queries:

            # FAISS RETRIEVAL
            try:

                faiss_docs = (
                    st.session_state.vector_store.similarity_search(
                        query,
                        k=RETRIEVAL_K
                    )
                )

                vector_results.append(faiss_docs)

            except Exception as e:

                print("FAISS retrieval error:", e)

            # BM25 RETRIEVAL
            try:

                bm25_docs = bm25_search(
                    st.session_state.bm25,
                    st.session_state.chunks,
                    query,
                    k=RETRIEVAL_K
                )

                bm25_results.append(bm25_docs)

            except Exception as e:

                print("BM25 retrieval error:", e)

        print(
            "\nFAISS results:",
            sum(len(result) for result in vector_results)
        )

        print(
            "BM25 results:",
            sum(len(result) for result in bm25_results)
        )

        # ====================================================
        # CHECK RETRIEVAL
        # ====================================================

        result_lists = vector_results + bm25_results

        if not result_lists:

            return (
                "No documents could be retrieved.",
                [],
                ""
            )

        # ====================================================
        # RRF FUSION
        # ====================================================

        print("\nSTEP: RRF Fusion")

        results = reciprocal_rank_fusion(result_lists)

        print("RRF results:", len(results))

        if not results:

            return (
                "No relevant documents were found.",
                [],
                ""
            )

        # ====================================================
        # RERANKING
        # ====================================================

        print("\nSTEP: Reranking")

        results = rerank_documents(
            transformed_query,
            results
        )

        print("Reranked results:", len(results))

        results = results[:RERANK_TOP_K]

        retrieved_documents = results.copy()

        # ====================================================
        # COMPRESSION
        # ====================================================

        print("\nSTEP: Context Processing")

        if USE_LLM_COMPRESSION:

            compressed_results = compress_documents(
                llm,
                transformed_query,
                results
            )

        else:

            compressed_results = results

            print("LLM compression skipped to save API usage.")

        print("Context documents:", len(compressed_results))

        # ====================================================
        # BUILD CONTEXT
        # ====================================================

        context = build_context(compressed_results)

        if not context.strip():

            return (
                "No useful context was found.",
                retrieved_documents,
                ""
            )

        # ====================================================
        # RAG GENERATION
        # ====================================================

        print("\nSTEP: RAG Generation")

        answer = st.session_state.rag_chain.invoke(
            {
                "question": question,
                "context": context,
                "chat_history": chat_history
            }
        )

        # NORMALIZE LANGCHAIN RESPONSE
        if hasattr(answer, "content"):
            answer = answer.content

        if not isinstance(answer, str):
            answer = str(answer)

        print("RAG generation completed.")

        # ====================================================
        # SAVE MEMORY
        # ====================================================

        current_memory.add_user_message(question)

        current_memory.add_ai_message(answer)

        print("Conversation memory saved successfully.")

        # ====================================================
        # RETURN RESULTS
        # ====================================================

        return (
            answer,
            retrieved_documents,
            context
        )

    except Exception as e:

        print("\n==============================")
        print("RAG PIPELINE ERROR")
        print("==============================")

        print("ERROR TYPE:", type(e).__name__)
        print("ERROR MESSAGE:", str(e))

        traceback.print_exc()

        print("==============================\n")

        raise


# ============================================================
# COMMAND LINE CHAT
# ============================================================

def chat():

    print("\nAI Research Assistant started.")

    while True:

        question = input("\nAsk a question: ")

        if question.lower() in ["exit", "quit", "bye"]:

            print("Goodbye!")
            break

        if not question.strip():
            continue

        try:

            answer, results, context = run_rag(question)

            print("\nANSWER:")
            print(answer)

            print("\nSOURCES:")

            for document in results:
                print(document.metadata)

        except Exception as e:

            print("Error:", e)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    chat()
