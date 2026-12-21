import json
import hashlib
from functools import lru_cache

from pathlib import Path

import numpy as np

from agent.skill_loader import SkillLoader
from retrieval.embedder import DocumentEmbedder


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_INDEX_DIR = (
    PROJECT_ROOT / "outputs" / "retrieval"
)


@lru_cache(maxsize=2)
def shared_embedder(model_name, device):
    return DocumentEmbedder(model_name=model_name, device=device)


class DocumentRetriever:

    def __init__(
        self,
        index_dir=DEFAULT_INDEX_DIR,
        device="cpu",
    ):

        self.index_dir = Path(index_dir)

        self.skill_loader = SkillLoader()

        self.chunks = self._load_json(
            "chunks.json"
        )

        self.metadata = self._load_json(
            "index_metadata.json"
        )

        self.embeddings = np.load(
            self.index_dir / "embeddings.npy",
            allow_pickle=False,
        )

        self._validate_index()

        self.embedder = shared_embedder(
            model_name=self.metadata["model_name"],
            device=device,
        )

    def _load_json(self, filename):

        path = self.index_dir / filename

        with path.open(
            "r",
            encoding="utf-8",
        ) as file:

            return json.load(file)

    def _validate_index(self):

        chunks_path = (
            self.index_dir / "chunks.json"
        )

        current_hash = hashlib.sha256(
            chunks_path.read_bytes()
        ).hexdigest()

        if current_hash != self.metadata["chunks_sha256"]:

            raise ValueError(
                "Stale index: chunks.json has changed. "
                "Regenerate embeddings."
            )

        expected_shape = tuple(
            self.metadata["embedding_shape"]
        )

        if self.embeddings.shape != expected_shape:

            raise ValueError(
                "Embedding shape mismatch"
            )

        if len(self.chunks) != len(self.embeddings):

            raise ValueError(
                "Chunk and embedding counts differ"
            )

        chunk_ids = [
            chunk["chunk_id"]
            for chunk in self.chunks
        ]

        if chunk_ids != self.metadata["chunk_ids"]:

            raise ValueError(
                "Chunk ordering mismatch"
            )

        if len(set(chunk_ids)) != len(chunk_ids):

            raise ValueError(
                "Duplicate chunk IDs"
            )

        if not np.isfinite(self.embeddings).all():

            raise ValueError(
                "Invalid embedding values"
            )

        norms = np.linalg.norm(
            self.embeddings,
            axis=1,
        )

        if not np.allclose(
            norms,
            1.0,
            atol=1e-5,
        ):

            raise ValueError(
                "Embeddings are not normalized"
            )

    def _candidate_indices(self, pages=None):

        if pages is None:

            return np.arange(
                len(self.chunks),
                dtype=int,
            )

        allowed_pages = set(pages)

        return np.array(
            [
                index
                for index, chunk in enumerate(
                    self.chunks
                )
                if chunk["reference_page"]
                in allowed_pages
            ],
            dtype=int,
        )

    def _format_result(
        self,
        index,
        score=None,
    ):

        chunk = self.chunks[index]

        return {
            "chunk_id": chunk["chunk_id"],
            "document": chunk["document"],
            "reference_page": chunk[
                "reference_page"
            ],
            "pdf_page": chunk["pdf_page"],
            "text": chunk["text"],
            "token_count": chunk["token_count"],
            "similarity": (
                float(score)
                if score is not None
                else None
            ),
        }

    def search(
        self,
        query,
        top_k=3,
        pages=None,
    ):

        if top_k <= 0:

            raise ValueError(
                "top_k must be positive"
            )

        candidates = self._candidate_indices(
            pages
        )

        if len(candidates) == 0:

            return []

        query_embedding = (
            self.embedder.embed_query(query)
        )

        candidate_embeddings = (
            self.embeddings[candidates]
        )

        scores = (
            candidate_embeddings @ query_embedding
        )

        ranked_positions = np.argsort(
            -scores,
            kind="stable",
        )[:top_k]

        return [
            self._format_result(
                candidates[position],
                scores[position],
            )
            for position in ranked_positions
        ]

    def retrieve_structured(
        self,
        criterion_id,
    ):

        criterion = (
            self.skill_loader.get_criterion(
                criterion_id
            )
        )

        candidates = self._candidate_indices(
            criterion["reference_pages"]
        )

        return [
            self._format_result(index)
            for index in candidates
        ]

    def retrieve_hybrid(
        self,
        criterion_id,
        query=None,
        top_k=3,
    ):

        criterion = (
            self.skill_loader.get_criterion(
                criterion_id
            )
        )

        if query is None:

            query = criterion["standard"]

        return self.search(
            query=query,
            top_k=top_k,
            pages=criterion["reference_pages"],
        )
