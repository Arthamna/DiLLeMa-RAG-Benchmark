from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Fusion,
    FusionQuery,
    Modifier,
    OptimizersConfigDiff,
    PointStruct,
    Prefetch,
    SparseVectorParams,
    VectorParams,
)

from ...shared.records import ChunkRecord
from .sparse import encode_sparse

LOGGER = logging.getLogger(__name__)
DENSE_VECTOR = "dense"
SPARSE_VECTOR = "bm25"
# Qdrant builds the HNSW index of a segment when it holds this many vectors (server default).
INDEXING_THRESHOLD = 20_000
UPSERT_ATTEMPTS = 6


class QdrantStore:
    """Persistent local Qdrant by default, or remote Qdrant through environment."""

    def __init__(self, index_root: str | Path, client: QdrantClient | None = None):
        self.index_root = Path(index_root)
        self._owns_client = client is None
        self.remote = False
        if client is not None:
            self.client = client
            return
        url = os.getenv("QDRANT_URL", "").strip()
        api_key = os.getenv("QDRANT_API_KEY", "").strip() or None
        if url:
            # The REST client waits 5 s by default. A busy server can take longer for one upsert.
            timeout = int(os.getenv("QDRANT_TIMEOUT", "300"))
            self.client = QdrantClient(url=url, api_key=api_key, timeout=timeout)
            self.remote = True
        else:
            self.index_root.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(self.index_root / "qdrant"))

    def close(self) -> None:
        if self._owns_client and hasattr(self.client, "close"):
            self.client.close()

    def recreate_collection(self, name: str, vector_size: int) -> None:
        if self.client.collection_exists(name):
            self.client.delete_collection(name)
        extra = {}
        if self.remote:
            # Bulk upload: no HNSW build while points arrive, payload on disk.
            # finish_indexing() turns HNSW on again after the last upsert.
            extra = {"optimizers_config": OptimizersConfigDiff(indexing_threshold=0), "on_disk_payload": True}
        self.client.create_collection(
            collection_name=name,
            vectors_config={DENSE_VECTOR: VectorParams(size=vector_size, distance=Distance.COSINE)},
            sparse_vectors_config={
                SPARSE_VECTOR: SparseVectorParams(modifier=Modifier.IDF),
            },
            **extra,
        )

    def finish_indexing(self, name: str, timeout_s: float | None = None) -> None:
        """Turn HNSW indexing on after a bulk upload and wait until the collection is green."""

        if not self.remote:
            return
        self.client.update_collection(
            collection_name=name, optimizers_config=OptimizersConfigDiff(indexing_threshold=INDEXING_THRESHOLD),
        )
        timeout_s = timeout_s if timeout_s is not None else float(os.getenv("QDRANT_INDEX_WAIT_S", "21600"))
        started = last_log = time.monotonic()
        while True:
            info = self.client.get_collection(name)
            status = str(getattr(info.status, "value", info.status)).casefold()
            if status == "green":
                LOGGER.info("Qdrant collection %s is indexed (%s points)", name, info.points_count)
                return
            now = time.monotonic()
            if now - started > timeout_s:
                raise TimeoutError(f"Qdrant collection {name} is still {status} after {timeout_s:.0f} s")
            if now - last_log >= 60:
                LOGGER.info("Waiting for Qdrant to build the HNSW index of %s (status %s, %.0f min)",
                            name, status, (now - started) / 60)
                last_log = now
                if status == "grey":
                    # Grey: optimization is pending but not started. A configuration update starts it.
                    self.client.update_collection(
                        collection_name=name,
                        optimizers_config=OptimizersConfigDiff(indexing_threshold=INDEXING_THRESHOLD),
                    )
            time.sleep(5)

    def _upsert(self, name: str, points: list[PointStruct]) -> None:
        # Point ids are deterministic (uuid5), so a repeated upsert is safe.
        for attempt in range(1, UPSERT_ATTEMPTS + 1):
            try:
                self.client.upsert(collection_name=name, points=points, wait=True)
                return
            except Exception as exc:  # timeouts and 5xx responses from a busy server
                if attempt == UPSERT_ATTEMPTS:
                    raise
                delay = min(2 ** attempt, 60)
                LOGGER.warning("Qdrant upsert failed (%s); attempt %d/%d, retry in %d s",
                               exc, attempt, UPSERT_ATTEMPTS, delay)
                time.sleep(delay)

    def add_chunks(self, name: str, chunks: list[ChunkRecord], vectors, batch_size: int = 128) -> None:
        for offset in range(0, len(chunks), batch_size):
            batch = chunks[offset : offset + batch_size]
            dense_batch = vectors[offset : offset + batch_size]
            points: list[PointStruct] = []
            for chunk, dense in zip(batch, dense_batch):
                payload = {
                    "document": chunk.text,
                    "chunk_id": chunk.id,
                    "document_id": chunk.document_id,
                    "dataset": chunk.dataset,
                    "language": chunk.language,
                    "evidence_text": chunk.evidence_text,
                    "parent_window": chunk.parent_window,
                    "parent_id": chunk.parent_id,
                    "source_path": chunk.source_path,
                    "title": chunk.title,
                    "metadata": chunk.metadata,
                }
                vector = dense.tolist() if hasattr(dense, "tolist") else list(dense)
                points.append(
                    PointStruct(
                        id=str(uuid5(NAMESPACE_URL, f"{name}:{chunk.id}")),
                        vector={DENSE_VECTOR: vector, SPARSE_VECTOR: encode_sparse(chunk.text)},
                        payload=payload,
                    )
                )
            self._upsert(name, points)

    def search(self, name: str, query_vector, query_text: str, limit: int) -> list:
        dense = query_vector.tolist() if hasattr(query_vector, "tolist") else list(query_vector)
        response = self.client.query_points(
            collection_name=name,
            prefetch=[
                Prefetch(query=dense, using=DENSE_VECTOR, limit=limit),
                Prefetch(query=encode_sparse(query_text), using=SPARSE_VECTOR, limit=limit),
            ],
            query=FusionQuery(fusion=Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
        return list(response.points)

    def count(self, name: str) -> int:
        return int(self.client.count(collection_name=name, exact=True).count)

