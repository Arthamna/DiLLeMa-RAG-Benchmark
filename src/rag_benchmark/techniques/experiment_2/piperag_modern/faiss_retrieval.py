"""Port of vendored ``qa/faiss_retrieval.py`` (patch P2) with an injectable encoder (PORT.md C3)."""

import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from .chunking import get_tokenizer
from .dataset_retro import ChunkedSequenceDataset, ShardedChunkedSequenceDataset
from .retrieval import RetrieverWithCache


class FaissRetriever(RetrieverWithCache):

    def __init__(
        self,
        index_dir: Path,
        spec_file: Path,
        encoder,
        nprobe: Optional[int] = 32,
        omp_threads: Optional[int] = None,
        num_neighbours: int = 2,
        num_continuation_chunks: int = 1,
        staleness_offset: int = 0,
        chunk_size: int = 64,
        pad_token_idx: int = 0,
        verbose: bool = False,
        tokenizer=None,
    ):
        import faiss

        super().__init__(num_neighbours, chunk_size * (1 + num_continuation_chunks))
        self.chunk_size = chunk_size
        self.pad_token_idx = pad_token_idx
        self.num_continuation_chunks = num_continuation_chunks
        self.staleness_offset = staleness_offset
        self.verbose = verbose

        self.index = faiss.read_index(str(index_dir))
        self.set_nprobe(nprobe)
        if omp_threads is not None:
            faiss.omp_set_num_threads(omp_threads)

        index_spec = json.load(Path(spec_file).open())
        index_base_dir = Path(index_dir).parent
        self.retrieval_dataset = ShardedChunkedSequenceDataset([
            ChunkedSequenceDataset(
                chunks=index_base_dir / shard["chunks"],
                seq2chunk=index_base_dir / shard["seq2chunk"],
                chunk2seq=index_base_dir / shard["chunk2seq"]
            )
            for shard in index_spec
        ])
        self.encoder = encoder
        if self.index.d != encoder.dim:
            raise ValueError(f"Index dimension {self.index.d} != encoder dimension {encoder.dim} ({encoder.spec.key})")
        self.tokenizer = tokenizer or get_tokenizer()

    def encode(self, texts):
        return self.encoder.encode_queries(texts)

    def retrieve_neighbours(self, chunks: torch.LongTensor):
        return super().retrieve_neighbours(chunks.cpu()).to(chunks.device)

    def set_nprobe(self, nprobe: Optional[int]):
        if nprobe is not None:
            self.nprobe = nprobe
            if hasattr(self.index, "nprobe"):
                self.index.nprobe = nprobe

    def neighbour_tokens_from_ids(self, retrieved_chunk_indices):
        neighbour_size = self.chunk_size * (1 + self.num_continuation_chunks)
        neighbours = []
        for neighbour_chunk_idx in retrieved_chunk_indices:
            neighbour_tokens = self.retrieval_dataset.get_chunk_tokens(
                neighbour_chunk_idx,
                include_continuation_chunks=self.num_continuation_chunks + 1  # retrieve an extra chunk for trimming
            )
            if neighbour_tokens is not None:
                retrieved_tokens_part = np.pad(neighbour_tokens, (0, neighbour_size + self.chunk_size - len(neighbour_tokens)), constant_values=self.pad_token_idx)
            else:
                retrieved_tokens_part = np.ones(neighbour_size + self.chunk_size) * self.pad_token_idx
            # remove the stale context
            if self.chunk_size != self.staleness_offset:
                retrieved_tokens_part = retrieved_tokens_part[self.staleness_offset: -(self.chunk_size - self.staleness_offset)]
            else:
                retrieved_tokens_part = retrieved_tokens_part[self.chunk_size:]
            neighbours.append(retrieved_tokens_part)
        return np.array(neighbours, dtype=np.int64).reshape((len(neighbours), neighbour_size))

    def get_neighbours_for_chunk(self, chunk: torch.LongTensor):
        """
        chunk - [chunk size]
        Returns:
         neighbours - [num neighbours, neighbour len]
        """
        chunk_text = self.tokenizer.decode(chunk, skip_special_tokens=True)
        embedding = self.encode([chunk_text])
        _, retrieved_chunk_indices = self.index.search(embedding, self.num_neighbours)
        neighbours = self.neighbour_tokens_from_ids(retrieved_chunk_indices[0])
        if self.verbose:
            print("Retrieving neighbours for chunk:", chunk_text)
            for i, tokens in enumerate(neighbours):
                print(f"Neighbour {i}:", self.tokenizer.decode(tokens, skip_special_tokens=True))
        return torch.tensor(neighbours, dtype=torch.int64)
