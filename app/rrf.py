def reciprocal_rank_fusion(result_lists, k=60):
    try:
        print("RRF started")
        print("Number of result lists:", len(result_lists))

        scores = {}
        documents = {}

        for result_list in result_lists:
            print("Processing list:", len(result_list))

            for rank, document in enumerate(result_list, start=1):

                source = document.metadata.get("source", "")
                content = document.page_content

                doc_id = source + "||" + content

                if doc_id not in scores:
                    scores[doc_id] = 0
                    documents[doc_id] = document

                scores[doc_id] += 1 / (k + rank)

        ranked_documents = sorted(
            scores.keys(),
            key=lambda x: scores[x],
            reverse=True
        )

        result = [documents[doc_id] for doc_id in ranked_documents]

        print("RRF completed:", len(result))
        return result

    except Exception as e:
        print("RRF ERROR:", repr(e))
        raise