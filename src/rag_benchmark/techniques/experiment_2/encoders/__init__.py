"""Text encoders shared by indexing (naive or late chunking) and query retrieval.

PipeRAG upstream hard-codes ``SentenceTransformer("all-MiniLM-L6-v2")`` for both
chunk and query embeddings. Here the encoder is a parameter (PORT.md C3), so
index and query side always use the same model.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True, slots=True)
class EncoderSpec:
    key: str
    model_name: str
    revision: str | None
    max_length: int
    query_prefix: str = ""
    passage_prefix: str = ""
    trust_remote_code: bool = False
    code_revision: str | None = None
    # Extra AutoConfig values. Jina-v2 allocates a [heads, n, n] ALiBi buffer with
    # n = max_position_embeddings (8192 → ~2 GB per model) and rebuilds it larger on
    # demand; ALiBi values do not depend on n, so starting small changes no output
    # (tests/test_late_chunking.py::test_jina_small_alibi_buffer_is_exact).
    config_overrides: tuple[tuple[str, Any], ...] = ()

    def public_dict(self) -> dict[str, Any]:
        return asdict(self)


ENCODERS: dict[str, EncoderSpec] = {
    # Upstream PipeRAG encoder. 512 position embeddings; sentence-transformers truncates at 256.
    "minilm": EncoderSpec(
        key="minilm",
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        max_length=512,
    ),
    # Main model of the late chunking paper (8192-token context, mean pooling).
    "jina-v2-small": EncoderSpec(
        key="jina-v2-small",
        model_name="jinaai/jina-embeddings-v2-small-en",
        revision="44e7d1d6caec8c883c2d4b207588504d519788d0",
        max_length=8192,
        trust_remote_code=True,
        code_revision="f3ec4cf7de7e561007f27c9efc7148b0bd713f81",
        config_overrides=(("max_position_embeddings", 512),),
    ),
}


def encoder_spec(key: str) -> EncoderSpec:
    try:
        return ENCODERS[key]
    except KeyError as exc:
        raise ValueError(f"Unknown encoder {key!r}; choose one of {sorted(ENCODERS)}") from exc


class TextEncoder:
    """A sentence-transformers mean-pooling model with access to its token embeddings."""

    def __init__(self, spec: EncoderSpec, device: str | None = None, batch_size: int = 64):
        import torch
        from sentence_transformers import SentenceTransformer

        from ....shared.device import resolve_torch_device

        self.spec = spec
        self.device = resolve_torch_device(f"{spec.key} encoder", device)
        self.batch_size = batch_size
        kwargs: dict[str, Any] = {"device": self.device, "trust_remote_code": spec.trust_remote_code}
        if spec.revision:
            kwargs["revision"] = spec.revision
        config_kwargs = dict(spec.config_overrides)
        if spec.code_revision:
            kwargs["model_kwargs"] = {"code_revision": spec.code_revision}
            config_kwargs["code_revision"] = spec.code_revision
        if config_kwargs:
            kwargs["config_kwargs"] = config_kwargs
        self.model = SentenceTransformer(spec.model_name, **kwargs)
        self.model.eval()
        if dict(spec.config_overrides).get("max_position_embeddings"):
            self._restore_position_buffers(torch, spec.max_length)
        pooling = self.model[1].get_config_dict() if len(self.model) > 1 else {}
        if not pooling.get("pooling_mode_mean_tokens", False):
            raise ValueError(f"{spec.model_name} does not use mean pooling; late chunking needs it")
        self._torch = torch

    def _restore_position_buffers(self, torch, size: int) -> None:
        """Give back the full-length index buffers that a small ``max_position_embeddings`` shrank.

        Only ALiBi models use the override; their ``position_ids``/``token_type_ids``
        buffers are plain ``arange``/zeros (no learned position embeddings).
        """

        embeddings = getattr(self.transformer, "embeddings", None)
        if embeddings is None or getattr(embeddings, "position_embedding_type", None) != "alibi":
            raise ValueError(f"{self.spec.model_name}: max_position_embeddings override is only safe for ALiBi models")
        device = embeddings.position_ids.device
        embeddings.register_buffer("position_ids", torch.arange(size, device=device).expand((1, -1)), persistent=False)
        embeddings.register_buffer("token_type_ids", torch.zeros((1, size), dtype=torch.long, device=device), persistent=False)

    @property
    def tokenizer(self):
        return self.model.tokenizer

    @property
    def transformer(self):
        return self.model[0].auto_model

    @property
    def dim(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            convert_to_numpy=True,
            output_value="sentence_embedding",
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode([self.spec.query_prefix + text for text in texts])

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode([self.spec.passage_prefix + text for text in texts])

    def token_embeddings(self, input_ids, attention_mask):
        """Last hidden state for one window, shape ``[1, n, dim]``."""

        with self._torch.no_grad():
            output = self.transformer(
                input_ids=input_ids.to(self.device), attention_mask=attention_mask.to(self.device),
            )
        return output[0]


_CACHE: dict[tuple[str, str | None], TextEncoder] = {}


def load_encoder(key: str, device: str | None = None) -> TextEncoder:
    cache_key = (key, device)
    if cache_key not in _CACHE:
        _CACHE[cache_key] = TextEncoder(encoder_spec(key), device=device)
    return _CACHE[cache_key]
