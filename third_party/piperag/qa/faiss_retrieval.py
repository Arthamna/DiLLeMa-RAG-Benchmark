"""
[DiLLeMa P2] RECONSTRUCTED FILE - not part of amazon-science/piperag@b6eb158.

`qa/generate_answer_using_faiss.py` and `qa/generate_retro_original_using_faiss.py`
import `FaissRetriever` from `faiss_retrieval`, but upstream never committed that
module. This reconstruction composes only upstream code paths:

  * index / spec loading and nprobe handling: `inference/faiss_server.py`
    (`FaissRetrievalService.__init__`, `set_nprobe`)
  * query embedding and neighbour token assembly, including the staleness
    trimming: `inference/faiss_server.py` (`FaissRetrievalService.Retrieve`)
  * per-chunk caching and query decoding: `src/retrieval.py`
    (`RetrieverWithCache`, `IndexServiceRetriever.get_neighbours_for_chunk`)

No retrieval logic is introduced beyond those upstream sources.
"""

import json
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from dataset_retro import ChunkedSequenceDataset, ShardedChunkedSequenceDataset
from retrieval import RetrieverWithCache
from data.tokenize_and_chunk import get_tokenizer


class FaissRetriever(RetrieverWithCache):

    def __init__(
        self,
        index_dir: Path,
        spec_file: Path,
        nprobe: Optional[int] = 32,
        omp_threads: Optional[int] = None,
        num_neighbours: int = 2,
        num_continuation_chunks: int = 1,
        staleness_offset: int = 0,
        chunk_size: int = 64,
        pad_token_idx: int = 0,
        verbose: bool = False,
    ):
        super().__init__(num_neighbours, chunk_size * (1 + num_continuation_chunks))
        self.chunk_size = chunk_size
        self.pad_token_idx = pad_token_idx
        self.num_continuation_chunks = num_continuation_chunks
        self.staleness_offset = staleness_offset
        self.verbose = verbose

        # faiss_server.FaissRetrievalService.__init__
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
        self.model_st = SentenceTransformer("all-MiniLM-L6-v2")
        self.tokenizer = get_tokenizer()

    def set_nprobe(self, nprobe: Optional[int]):
        # faiss_server.FaissRetrievalService.set_nprobe
        if nprobe is not None:
            self.nprobe = nprobe
            self.index.nprobe = nprobe

    def neighbour_tokens_from_ids(self, retrieved_chunk_indices):
        # faiss_server.FaissRetrievalService.Retrieve (token assembly + stale trimming)
        neighbour_size = self.chunk_size * (1 + self.num_continuation_chunks)
        neighbours = []
        for neighbour_chunk_idx in retrieved_chunk_indices:
            neighbour_tokens = self.retrieval_dataset.get_chunk_tokens(
                neighbour_chunk_idx,
                include_continuation_chunks=self.num_continuation_chunks + 1 # retrieve an extra chunk for trimming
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
        # retrieval.IndexServiceRetriever.get_neighbours_for_chunk (query text)
        chunk_text = self.tokenizer.decode(chunk, skip_special_tokens=True)
        embedding = self.model_st.encode(
            [chunk_text],
            convert_to_numpy=True,
            output_value="sentence_embedding",
            normalize_embeddings=True
        )
        _, retrieved_chunk_indices = self.index.search(embedding, self.num_neighbours)
        neighbours = self.neighbour_tokens_from_ids(retrieved_chunk_indices[0])
        if self.verbose:
            print("Retrieving neighbours for chunk:", chunk_text)
            for i, tokens in enumerate(neighbours):
                print(f"Neighbour {i}:", self.tokenizer.decode(tokens, skip_special_tokens=True))
        return torch.tensor(neighbours, dtype=torch.int64)
