from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Fixed by the upstream checkpoint and by hard-coded values in the vendored
# scripts (qa/README.md commands, evaluation_perplexity_all.py,
# evaluate_rag_performance.py). They are recorded, not configurable.
UPSTREAM_CHUNK_SIZE = 64
UPSTREAM_NUM_NEIGHBOURS = 2
UPSTREAM_CONTINUATION_CHUNKS = 1
PERPLEXITY_MODES = ("original", "stale", "stale_dynamic_nprobe", "no_retrieval", "one_retrieval",
                    "stale_without_additional_retrievals")
LATENCY_MODES = ("fixed_nprobe", "dynamic_nprobe", "RETRO_no_retrieval", "RETRO_one_retrieval")
# Upstream data/model/README.md tells you to extract the RETRO checkpoint here.
MODEL_DIR = Path(__file__).resolve().parent / "data" / "model"


def _resolve(base: Path, value: Any, field_name: str, default: str | None = None) -> Path:
    raw = str(value or default or "").strip()
    if not raw:
        raise ValueError(f"{field_name} is required")
    candidate = Path(raw).expanduser()
    return (candidate if candidate.is_absolute() else base / candidate).resolve()


@dataclass(frozen=True, slots=True)
class RetroConfig:
    """Host-side settings for running the vendored upstream PipeRAG scripts.

    ``model_dir`` must contain ``model.ckpt`` and ``retro.json``; it is mounted at
    ``$WORKSPACE/data/model`` because upstream hard-codes that location.
    ``data_dir`` is mounted at ``$WORKSPACE/data/datasets`` and holds chunk
    shards, FAISS indexes, question files and upstream outputs.
    """

    model_dir: Path
    data_dir: Path
    executor: str = "docker"
    compose_service: str = "piperag"
    index_type: str = "auto"
    pq_m: int = 64
    nprobe: int = 16
    max_new_tokens: int = 64
    omp_threads: int | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any], base: Path) -> "RetroConfig":
        omp = value.get("omp_threads")
        config = cls(
            model_dir=_resolve(base, value.get("model_dir"), "retro.model_dir", str(MODEL_DIR)),
            data_dir=_resolve(base, value.get("data_dir"), "retro.data_dir", "../../artifacts/piperag"),
            executor=str(value.get("executor") or "docker").strip().casefold(),
            compose_service=str(value.get("compose_service") or "piperag"),
            index_type=str(value.get("index_type") or "auto").strip(),
            pq_m=int(value.get("pq_m", 64)),
            nprobe=int(value.get("nprobe", 16)),
            max_new_tokens=int(value.get("max_new_tokens", 64)),
            omp_threads=None if omp in (None, "") else int(omp),
        )
        if config.executor not in {"docker", "local"}:
            raise ValueError("retro.executor must be docker or local")
        if min(config.pq_m, config.nprobe, config.max_new_tokens) <= 0:
            raise ValueError("retro numeric settings must be positive")
        if "-" in config.index_type:
            raise ValueError("retro.index_type cannot contain '-' (upstream rewrites '-' to '_' in perf paths)")
        return config

    @property
    def total_length(self) -> int:
        """Upstream ``--min_len/--max_len`` are total lengths including the 64-token prompt."""

        return UPSTREAM_CHUNK_SIZE + self.max_new_tokens

    def public_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["model_dir"] = str(self.model_dir)
        value["data_dir"] = str(self.data_dir)
        value.update({
            "chunk_size": UPSTREAM_CHUNK_SIZE,
            "num_neighbours": UPSTREAM_NUM_NEIGHBOURS,
            "continuation_chunks": UPSTREAM_CONTINUATION_CHUNKS,
            "total_length": self.total_length,
        })
        return value

    def fingerprint(self) -> str:
        """Index-relevant settings only; generation knobs must not force a rebuild."""

        payload = {"index_type": self.index_type, "pq_m": self.pq_m, "chunk_size": UPSTREAM_CHUNK_SIZE}
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class PaperEvaluationConfig:
    enabled: bool = True
    holdout_fraction: float = 0.10
    seed: int = 42
    perplexity_modes: tuple[str, ...] = ("original", "stale", "stale_dynamic_nprobe")
    latency_modes: tuple[str, ...] = ("fixed_nprobe", "dynamic_nprobe")
    latency_runs: int = 5
    server_name: str = "local_gpu"
    max_eval_batch_size: int | None = None
    query_embeddings_nq: int = 1000
    sbert_nq: int = 100
    profile_runs: int = 5
    max_profile_nprobe: int = 128
    onnx_prompt: str = "A retrieval-enhanced language model is"

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "PaperEvaluationConfig":
        defaults = cls()
        batch = value.get("max_eval_batch_size")
        config = cls(
            enabled=bool(value.get("enabled", True)),
            holdout_fraction=float(value.get("holdout_fraction", defaults.holdout_fraction)),
            seed=int(value.get("seed", defaults.seed)),
            perplexity_modes=tuple(str(v) for v in value.get("perplexity_modes", defaults.perplexity_modes)),
            latency_modes=tuple(str(v) for v in value.get("latency_modes", defaults.latency_modes)),
            latency_runs=int(value.get("latency_runs", defaults.latency_runs)),
            server_name=str(value.get("server_name") or defaults.server_name),
            max_eval_batch_size=None if batch in (None, "") else int(batch),
            query_embeddings_nq=int(value.get("query_embeddings_nq", defaults.query_embeddings_nq)),
            sbert_nq=int(value.get("sbert_nq", defaults.sbert_nq)),
            profile_runs=int(value.get("profile_runs", defaults.profile_runs)),
            max_profile_nprobe=int(value.get("max_profile_nprobe", defaults.max_profile_nprobe)),
            onnx_prompt=str(value.get("onnx_prompt") or defaults.onnx_prompt),
        )
        if not 0 < config.holdout_fraction < 1:
            raise ValueError("paper_evaluation.holdout_fraction must be between 0 and 1")
        unknown = set(config.perplexity_modes) - set(PERPLEXITY_MODES)
        if unknown:
            raise ValueError(f"Unknown perplexity_modes: {sorted(unknown)}")
        unknown = set(config.latency_modes) - set(LATENCY_MODES)
        if unknown:
            raise ValueError(f"Unknown latency_modes: {sorted(unknown)}")
        if not re.fullmatch(r"[A-Za-z0-9_.]+", config.server_name):
            raise ValueError("paper_evaluation.server_name may only contain letters, digits, '_' and '.'")
        if min(config.latency_runs, config.query_embeddings_nq, config.sbert_nq, config.profile_runs) <= 0:
            raise ValueError("paper evaluation counts must be positive")
        if config.max_eval_batch_size is not None and config.max_eval_batch_size <= 0:
            raise ValueError("paper_evaluation.max_eval_batch_size must be positive")
        return config


def auto_index_type(num_chunks: int, pq_m: int = 64) -> str:
    """Upstream naming ``IVF{nlist},PQ{m}`` sized for the domain corpus.

    ``nlist`` is the largest power of two with at least 39 training vectors per
    list (FAISS's own guideline), capped at upstream's largest 65536. PQ codebooks
    use 8 bits as upstream when there are at least 256 training vectors, otherwise
    the largest ``nbits`` FAISS can train (``2**nbits <= num_chunks``).
    """

    if num_chunks <= 0:
        raise ValueError("num_chunks must be positive")
    nlist = 1
    while nlist * 2 * 39 <= num_chunks and nlist * 2 <= 65536:
        nlist *= 2
    nbits = 8
    while nbits > 1 and (1 << nbits) > num_chunks:
        nbits -= 1
    suffix = "" if nbits == 8 else f"x{nbits}"
    return f"IVF{nlist},PQ{pq_m}{suffix}"


def index_warnings(num_chunks: int, index_type: str) -> list[str]:
    match = re.match(r"IVF(\d+),PQ\d+(?:x(\d+))?", index_type)
    if not match:
        return []
    nlist = int(match.group(1))
    nbits = int(match.group(2) or 8)
    messages = []
    if num_chunks < 39 * nlist:
        messages.append(f"{num_chunks} vectors < 39*nlist={39 * nlist}: IVF centroids are under-trained")
    if nbits < 8:
        messages.append(f"only {num_chunks} vectors: PQ uses {nbits}-bit codebooks instead of upstream's 8-bit")
    return messages


@dataclass(frozen=True, slots=True)
class PipeRagConfig:
    """Optional overrides for upstream's performance-model CLI flags.

    ``None`` means "do not pass the flag", so each vendored script keeps its own
    upstream default (they differ: e.g. ``extra_overhead_ms`` is 10 in
    ``faiss_server.py`` but 0 in ``evaluation_perplexity_all.py``).
    """

    extra_overhead_ms: int | None = None
    search_latency_budget_discount: float | None = None
    min_nprobe: int | None = None
    max_nprobe: int | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "PipeRagConfig":
        def optional(name, kind):
            raw = value.get(name)
            return None if raw in (None, "") else kind(raw)

        config = cls(
            extra_overhead_ms=optional("extra_overhead_ms", int),
            search_latency_budget_discount=optional("search_latency_budget_discount", float),
            min_nprobe=optional("min_nprobe", int),
            max_nprobe=optional("max_nprobe", int),
        )
        if config.search_latency_budget_discount is not None and not 0 < config.search_latency_budget_discount <= 1:
            raise ValueError("search_latency_budget_discount must be in (0, 1]")
        if config.min_nprobe is not None and config.max_nprobe is not None and config.max_nprobe < config.min_nprobe:
            raise ValueError("PipeRAG nprobe bounds are invalid")
        return config

    def cli_args(self) -> list[str]:
        args: list[str] = []
        for name in ("extra_overhead_ms", "search_latency_budget_discount", "min_nprobe", "max_nprobe"):
            value = getattr(self, name)
            if value is not None:
                args += [f"--{name}", str(value)]
        return args

    def public_dict(self) -> dict[str, Any]:
        return asdict(self)
