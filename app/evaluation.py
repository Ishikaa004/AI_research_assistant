
import os
import re
import traceback

from app.main import initialize_pipeline, run_rag
from app.evidence_selector import find_best_evidence
from app.nli_faithfulness import check_nli_support


# ============================================================
# CONFIGURATION
# ============================================================

TOP_K = 5

# Keep False initially to reduce Groq API usage.
RUN_ANSWER_CORRECTNESS = False

# Uses local NLI model for claim support.
RUN_NLI_FAITHFULNESS = True


# ============================================================
# 1. FIND RELEVANT RANKS
# ============================================================

def get_relevant_ranks(
    retrieved_documents,
    expected_source=None,
    expected_page=None
):
    if not expected_source:
        return []

    relevant_ranks = []

    for rank, document in enumerate(
        retrieved_documents,
        start=1
    ):

        source = document.metadata.get("source", "")
        page = document.metadata.get("page")

        source_matches = (
            expected_source.lower()
            in os.path.basename(source).lower()
        )

        if isinstance(expected_page, list):
            page_matches = page in expected_page
        elif expected_page is not None:
            page_matches = page == expected_page
        else:
            page_matches = True

        if source_matches and page_matches:
            relevant_ranks.append(rank)

    return relevant_ranks


# ============================================================
# 2. RETRIEVAL METRICS
# ============================================================

def evaluate_hit_at_k(
    retrieved_documents,
    expected_source,
    expected_page=None,
    k=5
):

    ranks = get_relevant_ranks(
        retrieved_documents,
        expected_source,
        expected_page
    )

    return float(any(rank <= k for rank in ranks))


def evaluate_recall_at_k(
    retrieved_documents,
    expected_source,
    expected_page=None,
    k=5
):
    """
    When expected_page is a list, calculates the fraction
    of expected pages represented in the top K results.

    When expected_page is a single page, this is binary recall.
    """

    if not expected_source or expected_page is None:
        return None

    if isinstance(expected_page, list):
        expected_pages = set(expected_page)
    else:
        expected_pages = {expected_page}

    if not expected_pages:
        return None

    found_pages = set()

    for document in retrieved_documents[:k]:

        source = document.metadata.get("source", "")
        page = document.metadata.get("page")

        source_matches = (
            expected_source.lower()
            in os.path.basename(source).lower()
        )

        if source_matches and page in expected_pages:
            found_pages.add(page)

    return len(found_pages) / len(expected_pages)


def evaluate_mrr_at_k(
    retrieved_documents,
    expected_source,
    expected_page=None,
    k=5
):

    ranks = get_relevant_ranks(
        retrieved_documents,
        expected_source,
        expected_page
    )

    for rank in ranks:
        if rank <= k:
            return 1.0 / rank

    return 0.0


# ============================================================
# 3. ANSWER CORRECTNESS
# ============================================================

def evaluate_answer(
    question,
    answer,
    expected_answer,
    llm
):

    if not expected_answer:
        return None

    if not answer:
        return 0.0

    prompt = f"""
You are evaluating a RAG system answer.

QUESTION:
{question}

EXPECTED ANSWER:
{expected_answer}

GENERATED ANSWER:
{answer}

Compare the meaning, not the exact wording.

Scoring:
1.0 = completely correct
0.8 = mostly correct
0.6 = partially correct
0.4 = substantially incomplete
0.2 = mostly incorrect
0.0 = completely incorrect

Do not use outside knowledge.
Return ONLY one number between 0 and 1.
"""

    try:

        response = llm.invoke(prompt)
        result = str(response.content).strip()

        match = re.fullmatch(
            r"(?:0(?:\.\d+)?|1(?:\.0+)?)",
            result
        )

        if not match:
            print("Invalid answer evaluation:", result)
            return None

        return float(result)

    except Exception as e:

        print("Answer correctness error:", e)
        return None


# ============================================================
# 4. EXTRACT CLAIMS
# ============================================================

def extract_claims(answer):
    """
    Extract simple factual sentences without an additional
    Groq call. This keeps evaluation API usage lower.
    """

    if not answer:
        return []

    # Split answer into sentences.
    sentences = re.split(
        r"(?<=[.!?])\s+|\n+",
        answer.strip()
    )

    claims = []

    for sentence in sentences:

        sentence = sentence.strip()

        sentence = re.sub(
            r"^\s*[-*•]\s*",
            "",
            sentence
        )

        sentence = re.sub(
            r"^\s*\d+[\.\)]\s*",
            "",
            sentence
        )

        if len(sentence.split()) >= 3:
            claims.append(sentence)

    return claims


# ============================================================
# 5. NLI FAITHFULNESS
# ============================================================

def evaluate_nli_faithfulness(
    answer,
    retrieved_documents
):

    if not answer or not retrieved_documents:
        return None

    claims = extract_claims(answer)

    if not claims:
        print("No factual claims found.")
        return None

    print(f"\nNLI claims extracted: {len(claims)}")

    supported_claims = 0
    evaluated_claims = 0

    for index, claim in enumerate(claims, start=1):

        print(f"\nClaim {index}: {claim}")

        try:

            evidence_document = find_best_evidence(
                claim,
                retrieved_documents
            )

            if evidence_document is None:
                print("No matching evidence found.")
                continue

            evidence = evidence_document.page_content

            result = check_nli_support(
                claim,
                evidence
            )

            # Normalize possible model outputs.
            if isinstance(result, dict):
                result = result.get("label", "")

            result = str(result).strip().upper()

            print("NLI result:", result)

            if result == "ENTAILMENT":

                supported_claims += 1
                evaluated_claims += 1

            elif result in [
                "CONTRADICTION",
                "NEUTRAL"
            ]:

                evaluated_claims += 1

            else:

                print("Unrecognized NLI result.")
                continue

        except Exception as e:

            print("NLI claim evaluation error:", e)

    if evaluated_claims == 0:
        return None

    score = supported_claims / evaluated_claims

    print(
        f"\nSupported claims: "
        f"{supported_claims}/{evaluated_claims}"
    )

    return score


# ============================================================
# 6. UNSUPPORTED QUESTION EVALUATION
# ============================================================

def evaluate_unsupported_answer(answer):

    if not answer:
        return 0.0

    answer = answer.lower().strip()

    refusal_phrases = [
        "i don't know based on the provided documents",
        "not mentioned in the provided documents",
        "not available in the provided context",
        "cannot find this information",
        "document does not contain this information",
        "could not find the answer",
        "not enough information in the context",
        "not provided in the document",
        "information is not available",
        "not found in the provided documents"
    ]

    return float(
        any(phrase in answer for phrase in refusal_phrases)
    )


# ============================================================
# 7. SAFE AVERAGE
# ============================================================

def calculate_average(scores):

    valid_scores = [
        score
        for score in scores
        if score is not None
    ]

    if not valid_scores:
        return None

    return sum(valid_scores) / len(valid_scores)


# ============================================================
# 8. RUN EVALUATION
# ============================================================

def run_evaluation(
    test_cases,
    document_path
):

    print("\n========================================")
    print("RAG EVALUATION")
    print("========================================")

    print("\nEvaluation document:")
    print(document_path)

    if not os.path.exists(document_path):
        raise FileNotFoundError(
            f"Document not found: {document_path}"
        )

    # --------------------------------------------------------
    # Initialize the pipeline
    # --------------------------------------------------------

    initialize_pipeline([document_path])

    print("\nEvaluation pipeline initialized.")

    # --------------------------------------------------------
    # Metric storage
    # --------------------------------------------------------

    hit_scores = []
    recall_scores = []
    mrr_scores = []

    answer_scores = []
    nli_scores = []
    unsupported_scores = []

    successful_tests = 0
    failed_tests = 0

    # --------------------------------------------------------
    # Run test cases
    # --------------------------------------------------------

    for index, test_case in enumerate(
        test_cases,
        start=1
    ):

        question = test_case["question"]

        expected_source = test_case.get("expected_source")
        expected_page = test_case.get("expected_page")
        expected_answer = test_case.get("expected_answer")

        expected_unsupported = test_case.get(
            "expected_unsupported",
            False
        )

        print("\n========================================")
        print(f"TEST {index}/{len(test_cases)}")
        print("========================================")

        print("\nQuestion:", question)

        # ----------------------------------------------------
        # Run RAG
        #
        # IMPORTANT:
        # Your main.py defines run_rag(question).
        # Do not pass use_memory, save_memory or verbose.
        # ----------------------------------------------------

        try:

            answer, retrieved_documents, context = run_rag(
                question
            )

            answer = str(answer)

            if not isinstance(retrieved_documents, list):
                raise TypeError(
                    "Retrieved documents must be a list."
                )

        except Exception as e:

            failed_tests += 1

            print("\nRAG execution failed:", e)
            traceback.print_exc()

            print("Skipping this test.")
            continue

        successful_tests += 1

        print("\nGenerated answer:")
        print(answer)

        # ----------------------------------------------------
        # Retrieval metrics
        # ----------------------------------------------------

        if expected_source and expected_page is not None:

            hit = evaluate_hit_at_k(
                retrieved_documents,
                expected_source,
                expected_page,
                TOP_K
            )

            recall = evaluate_recall_at_k(
                retrieved_documents,
                expected_source,
                expected_page,
                TOP_K
            )

            mrr = evaluate_mrr_at_k(
                retrieved_documents,
                expected_source,
                expected_page,
                TOP_K
            )

            hit_scores.append(hit)
            recall_scores.append(recall)
            mrr_scores.append(mrr)

            print("\nHit@5:", round(hit, 3))
            print("Recall@5:", round(recall, 3))
            print("MRR@5:", round(mrr, 3))

        else:

            print(
                "\nRetrieval metrics: N/A "
                "(expected page not specified)"
            )

        # ----------------------------------------------------
        # Answer correctness
        # ----------------------------------------------------

        if RUN_ANSWER_CORRECTNESS and expected_answer:

            from app.main import llm

            answer_score = evaluate_answer(
                question,
                answer,
                expected_answer,
                llm
            )

            if answer_score is not None:
                answer_scores.append(answer_score)

            print("Answer correctness:", answer_score)

        # ----------------------------------------------------
        # Unsupported question
        # ----------------------------------------------------

        if expected_unsupported:

            unsupported_score = (
                evaluate_unsupported_answer(answer)
            )

            unsupported_scores.append(
                unsupported_score
            )

            print(
                "Unsupported handling:",
                unsupported_score
            )

            continue

        # ----------------------------------------------------
        # NLI faithfulness
        # ----------------------------------------------------

        if RUN_NLI_FAITHFULNESS:

            nli_score = evaluate_nli_faithfulness(
                answer,
                retrieved_documents
            )

            if nli_score is not None:
                nli_scores.append(nli_score)

            print("NLI faithfulness:", nli_score)

        # ----------------------------------------------------
        # Retrieved sources
        # ----------------------------------------------------

        print("\nRetrieved sources:")

        seen_sources = set()

        for document in retrieved_documents:

            source = document.metadata.get(
                "source",
                "Unknown"
            )

            page = document.metadata.get("page")

            source_name = os.path.basename(source)

            source_key = (source_name, page)

            if source_key in seen_sources:
                continue

            seen_sources.add(source_key)

            if page is not None:
                print(f"- {source_name} (Page {page})")
            else:
                print(f"- {source_name}")

        if not retrieved_documents:
            print("- No supporting source found.")

    # ========================================================
    # FINAL RESULTS
    # ========================================================

    print("\n\n========================================")
    print("FINAL EVALUATION RESULTS")
    print("========================================")

    print(
        f"\nTotal test cases: {len(test_cases)}"
    )

    print(
        f"Successful tests: {successful_tests}"
    )

    print(
        f"Failed tests: {failed_tests}"
    )

    metrics = [
        ("Hit@5", hit_scores),
        ("Recall@5", recall_scores),
        ("MRR@5", mrr_scores),
        ("Answer correctness", answer_scores),
        ("NLI faithfulness", nli_scores),
        ("Unsupported handling", unsupported_scores)
    ]

    for name, scores in metrics:

        average = calculate_average(scores)

        if average is None:
            print(f"{name}: N/A")
        else:
            print(f"{name}: {average:.3f}")

    print("\nEvaluation completed.")


# ============================================================
# 9. DMDW MODULE 4 TEST DATASET
# ============================================================

if __name__ == "__main__":

    document_path = (
        r"C:\Users\Dell\Downloads\AI_research_assistant"
        r"\data\uploads\DMDW MOD 4.pdf"
    )

    test_cases = [

        {
            "question": "What is a decision tree?",
            "expected_source": "DMDW MOD 4.pdf",
            "expected_page": None,
            "expected_answer": (
                "A decision tree is a tree-based model used "
                "for classification or regression. It represents "
                "decisions using nodes, branches and leaf nodes."
            )
        },

        {
            "question": "Explain the advantages of decision trees.",
            "expected_source": "DMDW MOD 4.pdf",
            "expected_page": None,
            "expected_answer": (
                "Decision trees are easy to understand and "
                "interpret and can be used for classification "
                "and regression."
            )
        },

        {
            "question": "What is Naive Bayes and what is its assumption?",
            "expected_source": "DMDW MOD 4.pdf",
            "expected_page": None,
            "expected_answer": (
                "Naive Bayes is a probabilistic classification "
                "algorithm based on Bayes' theorem. It assumes "
                "conditional independence of features given the class."
            )
        },

        {
            "question": "Explain the confusion matrix in detail.",
            "expected_source": "DMDW MOD 4.pdf",
            "expected_page": None,
            "expected_answer": (
                "A confusion matrix compares actual and predicted "
                "classification results using true positives, "
                "true negatives, false positives and false negatives."
            )
        },

        {
            "question": "What is entropy?",
            "expected_source": "DMDW MOD 4.pdf",
            "expected_page": None,
            "expected_answer": (
                "Entropy measures uncertainty or impurity in a dataset."
            )
        },

        {
            "question": "What is the information gain formula?",
            "expected_source": "DMDW MOD 4.pdf",
            "expected_page": None,
            "expected_answer": (
                "Information Gain equals parent entropy minus "
                "the weighted entropy of the child nodes."
            )
        },

        {
            "question": "Explain Bayes theorem.",
            "expected_source": "DMDW MOD 4.pdf",
            "expected_page": None,
            "expected_answer": (
                "P(A given B) equals P(B given A) multiplied "
                "by P(A), divided by P(B)."
            )
        },

        {
            "question": (
                "What is the difference between classification "
                "and regression?"
            ),
            "expected_source": "DMDW MOD 4.pdf",
            "expected_page": None,
            "expected_answer": (
                "Classification predicts categorical class labels, "
                "whereas regression predicts continuous numerical values."
            )
        },

        {
            "question": "Explain the working of a decision tree.",
            "expected_source": "DMDW MOD 4.pdf",
            "expected_page": None,
            "expected_answer": (
                "A decision tree recursively splits data based "
                "on selected features and decision criteria until "
                "leaf nodes produce predictions."
            )
        },

        {
            "question": (
                "What is the difference between entropy "
                "and information gain?"
            ),
            "expected_source": "DMDW MOD 4.pdf",
            "expected_page": None,
            "expected_answer": (
                "Entropy measures impurity or uncertainty, whereas "
                "information gain measures the reduction in entropy "
                "after a split."
            )
        },

        {
            "question": (
                "What is the population of India according "
                "to this document?"
            ),
            "expected_source": None,
            "expected_page": None,
            "expected_answer": None,
            "expected_unsupported": True
        }
    ]

    run_evaluation(
        test_cases,
        document_path
    )
