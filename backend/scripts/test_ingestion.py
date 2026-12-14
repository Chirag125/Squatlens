import json

from pathlib import Path
from collections import Counter
from statistics import mean

from agent.skill_loader import SkillLoader
from retrieval.document_loader import DocumentLoader
from retrieval.chunker import DocumentChunker


PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "retrieval"
)


def save_json(data, path):

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
        )


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    skill = SkillLoader()
    source = skill.get_metadata()["source"]

    document_path = (
        PROJECT_ROOT
        / "data"
        / "documents"
        / source["file"]
    )

    print("\n--- Document Loading ---")

    loader = DocumentLoader(
        path=document_path,
        reference_page_offset=source[
            "reference_page_offset"
        ],
    )

    pages = loader.load()

    print("Reference pages:", len(pages))

    empty_pages = [
        page["reference_page"]
        for page in pages
        if not page["has_text"]
    ]

    print("Empty pages:", empty_pages)

    print(
        "Total characters:",
        sum(
            page["character_count"]
            for page in pages
        ),
    )

    save_json(
        pages,
        OUTPUT_DIR / "pages.json",
    )

    print("\n--- Document Chunking ---")

    chunker = DocumentChunker(
        chunk_size=350,
        overlap=50,
    )

    chunks = chunker.chunk_documents(pages)

    if not chunks:
        raise ValueError("No chunks generated")

    token_counts = [
        chunk["token_count"]
        for chunk in chunks
    ]

    print("Total chunks:", len(chunks))
    print("Minimum tokens:", min(token_counts))
    print("Maximum tokens:", max(token_counts))
    print(
        "Average tokens:",
        round(mean(token_counts), 2),
    )

    print("\n--- Chunks Per Page ---")

    page_counts = Counter(
        chunk["reference_page"]
        for chunk in chunks
    )

    for page, count in sorted(page_counts.items()):
        print(f"Page {page}: {count} chunks")

    print("\n--- Criterion Coverage ---")

    for criterion in skill.get_all_criteria():

        missing_pages = [
            page
            for page in criterion["reference_pages"]
            if page not in page_counts
        ]

        print(
            criterion["id"],
            "Missing pages:",
            missing_pages,
        )

    print("\n--- Sample Chunk ---")

    sample = next(
        (
            chunk
            for chunk in chunks
            if chunk["reference_page"] == 2
        ),
        chunks[0],
    )

    print("Chunk ID:", sample["chunk_id"])
    print("Reference page:", sample["reference_page"])
    print("PDF page:", sample["pdf_page"])
    print("Tokens:", sample["token_count"])
    print("\nText:\n", sample["text"])

    save_json(
        chunks,
        OUTPUT_DIR / "chunks.json",
    )

    print("\nSaved:", OUTPUT_DIR / "pages.json")
    print("Saved:", OUTPUT_DIR / "chunks.json")

    print("\nIngestion completed successfully.")


if __name__ == "__main__":
    main()