"""Port of the retriever classes in vendored ``src/retrieval.py`` (PORT.md C3).

``Retriever``, ``RetrieverWithCache`` and ``DummyRetriever`` are copied as they are.
The HTTP index-service classes and the ``SentenceTransformer`` demo are left out
because the QA and perplexity paths do not use them.
"""

from abc import ABC, abstractmethod

import torch


class Retriever(ABC):

    @property
    @abstractmethod
    def num_neighbours(self):
        pass

    @property
    @abstractmethod
    def neighbour_len(self):
        pass

    @abstractmethod
    def retrieve_neighbours(self, chunks: torch.LongTensor):
        """
        chunks:     [batch size, chunk size]

        Returns:
          neighbours:  [batch size, num neighbours, neighbour len]
        """
        pass


class RetrieverWithCache(Retriever):

    def __init__(self, num_neighbours: int, neighbour_len: int):
        self._num_neighbours = num_neighbours
        self._neighbour_len = neighbour_len
        self.cached_chunks = None
        self.cached_neighbours = None

    @property
    def num_neighbours(self):
        return self._num_neighbours

    @property
    def neighbour_len(self):
        return self._neighbour_len

    @abstractmethod
    def get_neighbours_for_chunk(self, chunk: torch.LongTensor):
        """
        chunk - [chunk size]
        Returns:
         neighbours - [num neighbours, neighbour len]
        """
        raise NotImplementedError()

    def retrieve_neighbours(self, chunks: torch.LongTensor):

        if self.cached_chunks is None and self.cached_neighbours is None:
            self.cached_chunks = torch.zeros((0, chunks.shape[1]), dtype=torch.int64)
            self.cached_neighbours = torch.zeros((0, self.num_neighbours, self.neighbour_len), dtype=torch.int64)

        cache_matches = torch.all(chunks[:, None, :] == self.cached_chunks[None, :, :], dim=-1)

        ret = torch.zeros((chunks.shape[0], self.num_neighbours, self.neighbour_len), dtype=torch.int64)
        for chunk_idx in range(chunks.shape[0]):
            cache_idx = cache_matches[chunk_idx].nonzero()[:, 0]
            if cache_idx.shape[0] == 1:
                ret[chunk_idx, :, :] = self.cached_neighbours[cache_idx[0]]
            else:
                neighbours = self.get_neighbours_for_chunk(chunks[chunk_idx])
                ret[chunk_idx, :, :] = neighbours

                # Add to cache
                self.cached_chunks = torch.concat((self.cached_chunks, chunks[[chunk_idx]]))
                self.cached_neighbours = torch.concat((self.cached_neighbours, neighbours[None, ...]))

        return ret


class DummyRetriever(Retriever):

    def __init__(self, num_neighbours: int, neighbour_len: int):
        self._num_neighbours = num_neighbours
        self._neighbour_len = neighbour_len

    @property
    def num_neighbours(self):
        return self._num_neighbours

    @property
    def neighbour_len(self):
        return self._neighbour_len

    def retrieve_neighbours(self, chunks: torch.LongTensor):
        return torch.ones(
            (chunks.shape[0], self.num_neighbours, self.neighbour_len),
            dtype=torch.int64,
            device=chunks.device
        )
