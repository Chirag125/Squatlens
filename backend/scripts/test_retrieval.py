import time

from statistics import mean

from retrieval.retriever import DocumentRetriever


TEST_CASES = [
    {
        "criterion_id": "squat_depth",
        "query": "How deep should a person squat?",
        "relevant_pages": {2, 15},
    },
    {
        "criterion_id": "vertical_bar_path",
        "query": "Why should the barbell move vertically?",
        "relevant_pages": {6, 7},
    },
    {
        "criterion_id": "midfoot_alignment",
        "query": (
            "How does barbell load affect its "
            "position relative to the midfoot?"
        ),
        "relevant_pages": {8, 9, 10, 11},
    },
    {
        "criterion_id": "bar_placement",
        "query": (
            "Where should the bar rest "
            "during a low-bar squat?"
        ),
        "relevant_pages": {13, 29, 30},
    },
    {
        "criterion_id": "hip_drive",
        "query": (
            "How should the hips move "
            "when ascending from the bottom?"
        ),
        "relevant_pages": {22, 23, 35},
    },
    {
        "criterion_id": "eye_gaze",
        "query": "Where should the lifter look?",
        "relevant_pages": {23, 24, 25, 26},
    },
]


def calculate_metrics(results, relevant_pages):

    retrieved_pages = [
        result["reference_page"]
        for result in results
    ]

    matched_pages = (
        set(retrieved_pages) & relevant_pages
    )

    recall = (
        len(matched_pages) / len(relevant_pages)
    )

    hit = int(bool(matched_pages))

    reciprocal_rank = 0.0

    for rank, page in enumerate(
        retrieved_pages,
        start=1,
    ):

        if page in relevant_pages:

            reciprocal_rank = 1.0 / rank

            break

    precision = (
        sum(
            page in relevant_pages
            for page in retrieved_pages
        ) / len(retrieved_pages)
        if retrieved_pages
        else 0.0
    )

    return {
        "page_recall": recall,
        "chunk_page_precision": precision,
        "hit": hit,
        "reciprocal_rank": reciprocal_rank,
    }


def print_results(results):

    for rank, result in enumerate(
        results,
        start=1,
    ):

        score = result["similarity"]

        score_text = (
            f"{score:.4f}"
            if score is not None
            else "N/A"
        )

        print(
            f"Rank {rank} | "
            f"{result['chunk_id']} | "
            f"Page {result['reference_page']} | "
            f"Score {score_text}"
        )

        print(
            result["text"][:250]
            .replace("\n", " ")
        )

        print()


def main():

    retriever = DocumentRetriever()

    top_k = 3

    summaries = {
        "semantic": [],
        "structured": [],
        "hybrid": [],
    }

    # Warm up the model before timing.
    retriever.search(
        "Squat technique",
        top_k=1,
    )

    for case in TEST_CASES:

        criterion_id = case["criterion_id"]
        query = case["query"]

        print("\n" + "=" * 70)

        print("Criterion:", criterion_id)
        print("Query:", query)

        print(
            "Relevant pages:",
            sorted(case["relevant_pages"]),
        )

        retrieval_methods = {
            "semantic": lambda: retriever.search(
                query,
                top_k=top_k,
            ),
            "structured": lambda: (
                retriever.retrieve_structured(
                    criterion_id
                )[:top_k]
            ),
            "hybrid": lambda: (
                retriever.retrieve_hybrid(
                    criterion_id,
                    query=query,
                    top_k=top_k,
                )
            ),
        }

        for mode, retrieve in (
            retrieval_methods.items()
        ):

            start = time.perf_counter()

            results = retrieve()

            elapsed_ms = (
                time.perf_counter() - start
            ) * 1000

            metrics = calculate_metrics(
                results,
                case["relevant_pages"],
            )

            metrics["latency_ms"] = elapsed_ms

            summaries[mode].append(metrics)

            print(f"\n--- {mode.upper()} ---")

            print_results(results)

            print(
                "Page Recall@3:",
                round(metrics["page_recall"], 4),
            )

            print(
                "Page-based Precision@3:",
                round(
                    metrics["chunk_page_precision"],
                    4,
                ),
            )

            print("Hit@3:", metrics["hit"])

            print(
                "RR@3:",
                round(
                    metrics["reciprocal_rank"],
                    4,
                ),
            )

            print(
                "Latency:",
                round(elapsed_ms, 2),
                "ms",
            )

    print("\n" + "=" * 70)
    print("AGGREGATE RESULTS")
    print("=" * 70)

    for mode, results in summaries.items():

        print(f"\n--- {mode.upper()} ---")

        for metric in (
            "page_recall",
            "chunk_page_precision",
            "hit",
            "reciprocal_rank",
            "latency_ms",
        ):

            average = mean(
                result[metric]
                for result in results
            )

            print(
                f"{metric}: {average:.4f}"
            )


if __name__ == "__main__":
    main()