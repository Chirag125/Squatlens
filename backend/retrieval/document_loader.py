from pathlib import Path

import pymupdf


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DOCUMENT_PATH = (
    PROJECT_ROOT
    / "data"
    / "documents"
    / "AI_Engineer_Hiring_Assignment.pdf"
)


class DocumentLoader:

    def __init__(
        self,
        path=DEFAULT_DOCUMENT_PATH,
        reference_page_offset=3,
    ):
        self.path = Path(path)
        self.reference_page_offset = reference_page_offset

    def load(self):

        if not self.path.exists():
            raise FileNotFoundError(
                f"Document not found: {self.path}"
            )

        pages = []

        with pymupdf.open(self.path) as document:

            if not 0 <= self.reference_page_offset < len(document):
                raise ValueError("Invalid reference page offset")

            for page_index in range(
                self.reference_page_offset,
                len(document),
            ):

                page = document[page_index]

                text = page.get_text(
                    "text",
                    sort=True
                ).strip()

                pages.append({
                    "document": self.path.name,
                    "pdf_page": page_index + 1,
                    "reference_page": (
                        page_index
                        - self.reference_page_offset
                        + 1
                    ),
                    "text": text,
                    "character_count": len(text),
                    "has_text": bool(text),
                })

        return pages