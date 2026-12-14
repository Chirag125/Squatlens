from pathlib import Path

import numpy as np

from sentence_transformers import SentenceTransformer


DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class DocumentEmbedder:

    QUERY_PREFIX = (
        "Represent this sentence for searching "
        "relevant passages: "
    )

    def __init__(
        self,
        model_name=DEFAULT_MODEL,
        device="cpu",
        batch_size=16,
    ):

        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size

        self.model = SentenceTransformer(
            model_name,
            device=device,
        )

    def embed_documents(self, chunks):

        if not chunks:
            raise ValueError("No chunks to embed")

        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )

        return embeddings.astype(np.float32)

    def embed_query(self, query):

        if not query.strip():
            raise ValueError("Query cannot be empty")

        query_text = self.QUERY_PREFIX + query

        embedding = self.model.encode(
            query_text,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        return embedding.astype(np.float32)

    def save_embeddings(self, embeddings, path):

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        np.save(path, embeddings)

    def load_embeddings(self, path):

        return np.load(
            path,
            allow_pickle=False,
        )

    def get_metadata(self):

        return {
            "model_name": self.model_name,
            "device": self.device,
            "batch_size": self.batch_size,
            "embedding_dimension": (
                self.model.get_embedding_dimension()
            ),
            "normalized": True,
        }