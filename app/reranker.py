
import re

STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were",
    "what", "how", "why", "when", "where", "which",
    "and", "or", "of", "to", "in", "on", "for",
    "with", "did", "do", "does"
}


def tokenize(text):
    """Convert text into lowercase words and remove stop words."""

    words = re.findall(
        r"\b[a-zA-Z0-9]+\b",
        text.lower()
    )

    return [
        word
        for word in words
        if word not in STOP_WORDS
    ]


def rerank_documents(question, documents):
    """
    Rerank retrieved documents based on their
    keyword similarity with the question.

    Exact word match: 2 points
    Prefix match: 1 point
    """

    try:
        print("\nRERANKING STARTED")

        question_words = set(tokenize(question))

        print("Question words:", question_words)
        print("Documents received:", len(documents))

        scored_documents = []

        for document in documents:

            document_words = set(
                tokenize(document.page_content)
            )

            score = 0

            for q_word in question_words:

                if q_word in document_words:
                    score += 2

                elif any(
                    q_word.startswith(d_word)
                    or d_word.startswith(q_word)
                    for d_word in document_words
                ):
                    score += 1

            scored_documents.append(
                (document, score)
            )

        # Sort documents by score (highest first)
        scored_documents.sort(
            key=lambda x: x[1],
            reverse=True
        )

        ranked_documents = [
            document
            for document, score in scored_documents
        ]

        print("RERANKING COMPLETED")
        print("Documents after reranking:", len(ranked_documents))

        return ranked_documents

    except Exception as e:

        print("RERANKER ERROR:", repr(e))
        raise
