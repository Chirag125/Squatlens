import json
import time
import hashlib

from pathlib import Path

import numpy as np

from retrieval.embedder import DocumentEmbedder


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RETRIEVAL_DIR = (
    PROJECT_ROOT / "outputs" / "retrieval"
)


def main():

    chunks_path = RETRIEVAL_DIR / "chunks.json"

    with chunks_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        chunks = json.load(file)

    print("\n--- Loading Embedding Model ---")

    start = time.perf_counter()

    embedder = DocumentEmbedder(
        device="cpu",
        batch_size=16,
    )

    model_load_time = (
        time.perf_counter() - start
    )

    print(embedder.get_metadata())

    print(
        "Model load time:",
        round(model_load_time, 2),
        "seconds",
    )

    print("\n--- Document Embedding ---")

    start = time.perf_counter()

    embeddings = embedder.embed_documents(
        chunks
    )

    elapsed = time.perf_counter() - start

    print("Total chunks:", len(chunks))
    print("Embedding shape:", embeddings.shape)
    print("Data type:", embeddings.dtype)

    print(
        "Embedding time:",
        round(elapsed, 3),
        "seconds",
    )

    print(
        "Throughput:",
        round(len(chunks) / elapsed, 2),
        "chunks/sec",
    )

    print("\n--- Embedding Validation ---")

    assert embeddings.shape == (
        len(chunks),
        embedder.model.get_sentence_embedding_dimension(),
    )

    assert np.isfinite(embeddings).all()

    norms = np.linalg.norm(
        embeddings,
        axis=1,
    )

    assert np.allclose(
        norms,
        1.0,
        atol=1e-5,
    )

    print("Minimum norm:", norms.min())
    print("Maximum norm:", norms.max())
    print("Average norm:", norms.mean())
    print("Validation passed.")

    output_path = (
        RETRIEVAL_DIR / "embeddings.npy"
    )

    embedder.save_embeddings(
        embeddings,
        output_path,
    )

    metadata = embedder.get_metadata()

    metadata.update({
        "chunk_count": len(chunks),
        "embedding_shape": list(
            embeddings.shape
        ),
        "embedding_seconds": elapsed,
        "chunk_ids": [
            chunk["chunk_id"]
            for chunk in chunks
        ],
        "chunks_sha256": hashlib.sha256(
            chunks_path.read_bytes()
        ).hexdigest(),
    })

    with (
        RETRIEVAL_DIR / "index_metadata.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            metadata,
            file,
            indent=2,
        )

    print("\n--- Initial Semantic Search ---")

    query = (
        "How deep should a person squat?"
    )

    query_embedding = embedder.embed_query(
        query
    )

    scores = embeddings @ query_embedding

    top_indices = np.argsort(scores)[::-1][:3]

    print("Query:", query)

    for rank, index in enumerate(
        top_indices,
        start=1,
    ):

        chunk = chunks[index]

        print(f"\nRank: {rank}")

        print(
            "Similarity:",
            round(float(scores[index]), 4),
        )

        print("Chunk:", chunk["chunk_id"])

        print(
            "Reference page:",
            chunk["reference_page"],
        )

        print(
            "Text:",
            chunk["text"][:500],
        )

    print("\nSaved:", output_path)

    print(
        "Embedding storage:",
        round(embeddings.nbytes / 1024, 2),
        "KB",
    )

    print("\nEmbedding pipeline completed.")


if __name__ == "__main__":
    main()