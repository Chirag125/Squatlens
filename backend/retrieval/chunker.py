from transformers import AutoTokenizer


DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class DocumentChunker:

    def __init__(
        self,
        model_name=DEFAULT_MODEL,
        chunk_size=350,
        overlap=50,
    ):

        if chunk_size <= 0:
            raise ValueError(
                "Chunk size must be positive"
            )

        if not 0 <= overlap < chunk_size:
            raise ValueError(
                "Overlap must be smaller than chunk size"
            )

        self.chunk_size = chunk_size
        self.overlap = overlap
        self.stride = chunk_size - overlap

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=True,
        )

    def chunk_page(self, page):

        text = page["text"]

        if not text.strip():
            return []

        encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
            verbose=False,
        )

        offsets = encoded["offset_mapping"]

        chunks = []
        start = 0
        chunk_index = 0

        while start < len(offsets):

            end = min(
                start + self.chunk_size,
                len(offsets),
            )

            char_start = offsets[start][0]
            char_end = offsets[end - 1][1]

            chunk_text = text[char_start:char_end]

            chunks.append({
                "chunk_id": (
                    f"p{page['reference_page']:03d}"
                    f"_c{chunk_index:03d}"
                ),
                "document": page["document"],
                "reference_page": page["reference_page"],
                "pdf_page": page["pdf_page"],
                "text": chunk_text,
                "token_count": end - start,
                "start_token": start,
                "end_token": end,
                "char_start": char_start,
                "char_end": char_end,
            })

            chunk_index += 1

            if end == len(offsets):
                break

            start += self.stride

        return chunks

    def chunk_documents(self, pages):

        chunks = []

        for page in pages:
            chunks.extend(
                self.chunk_page(page)
            )

        return chunks