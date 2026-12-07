"""Settings for the modern PipeRAG + late chunking experiment (``experiment:`` block of the YAML)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ...shared.datasets import DATASETS, dataset_task
from .encoders import ENCODERS
from .late_chunking.embedder import STRATEGIES
from .piperag_modern.perplexity import MODES as PERPLEXITY_MODES

# Fixed by the RETRO checkpoint (same values as techniques/piperag/config.py).
CHUNK_SIZE = 64
NUM_NEIGHBOURS = 2
CONTINUATION_CHUNKS = 1
GENERATORS = ("retro", "piperag")


def _resolve(base: Path, value: Any, default: str) -> Path:
    candidate = Path(str(value or default)).expanduser()
    return (candidate if candidate.is_absolute() else base / candidate).resolve()


@dataclass(frozen=True, slots=True)
class Variant:
    """One way of building the chunk index: an encoder plus naive or late chunk embeddings."""

    name: str
    encoder: str
    chunking: str = "naive"
    macro_size: int = 0
    overlap: int = 0

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Variant":
        encoder = str(value["encoder"])
        if encoder not in ENCODERS:
            raise ValueError(f"variant encoder must be one of {sorted(ENCODERS)}")
        chunking = str(value.get("chunking") or "naive")
        if chunking not in STRATEGIES:
            raise ValueError(f"variant chunking must be one of {STRATEGIES}")
        macro = int(value.get("macro_size") or (ENCODERS[encoder].max_length if chunking == "late" else 0))
        variant = cls(name=str(value["name"]), encoder=encoder, chunking=chunking, macro_size=macro,
                      overlap=int(value.get("overlap") or 0))
        if not variant.name.replace("_", "").isalnum():
            raise ValueError(f"variant name may only contain letters, digits and '_': {variant.name}")
        if chunking == "late":
            if not 0 < variant.macro_size <= ENCODERS[encoder].max_length:
                raise ValueError(f"{variant.name}: macro_size must be in [1, {ENCODERS[encoder].max_length}]")
            if not 0 <= variant.overlap < variant.macro_size:
                raise ValueError(f"{variant.name}: overlap must be in [0, macro_size)")
        return variant

    def fingerprint(self) -> str:
        payload = {**asdict(self), "encoder_spec": ENCODERS[self.encoder].public_dict(), "chunk_size": CHUNK_SIZE}
        payload.pop("name")
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


DEFAULT_VARIANTS = (
    {"name": "naive_minilm", "encoder": "minilm", "chunking": "naive"},
    {"name": "late_minilm", "encoder": "minilm", "chunking": "late", "macro_size": 512, "overlap": 128},
    {"name": "naive_jina", "encoder": "jina-v2-small", "chunking": "naive"},
    {"name": "late_jina", "encoder": "jina-v2-small", "chunking": "late", "macro_size": 8192, "overlap": 256},
)


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    dataset: str
    source: Path
    data_dir: Path
    model_dir: Path
    variants: tuple[Variant, ...]
    generators: tuple[str, ...] = GENERATORS
    nprobe: int = 16
    max_new_tokens: int = 64
    index_type: str = "auto"
    pq_m: int = 64
    omp_threads: int | None = None
    export_neighbours: int = 100
    paper: bool = False
    holdout_fraction: float = 0.10
    seed: int = 42
    perplexity_modes: tuple[str, ...] = ("original", "stale")
    perplexity_max_len: int = 1024
    perplexity_batch_size: int = 8
    device: str | None = None
    evaluation_split: str = "test"
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> "ExperimentConfig":
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        base = path.resolve().parent
        dataset = str(raw.get("dataset") or "").casefold()
        if dataset not in DATASETS:
            raise ValueError(f"dataset must be one of {', '.join(DATASETS)}")
        if dataset_task(dataset) != "qa":
            raise ValueError("the late chunking experiment evaluates QA datasets (its, uniqa, nq_open)")
        retro = raw.get("retro") or {}
        exp = raw.get("experiment") or {}
        paper = raw.get("paper_evaluation") or {}
        variants = tuple(Variant.from_dict(item) for item in (exp.get("variants") or DEFAULT_VARIANTS))
        if len({v.name for v in variants}) != len(variants):
            raise ValueError("variant names must be unique")
        generators = tuple(str(item) for item in (exp.get("generators") or GENERATORS))
        if set(generators) - set(GENERATORS):
            raise ValueError(f"generators must be a subset of {GENERATORS}")
        modes = tuple(str(item) for item in (exp.get("perplexity_modes") or ("original", "stale")))
        if set(modes) - set(PERPLEXITY_MODES):
            raise ValueError(f"perplexity_modes must be a subset of {sorted(PERPLEXITY_MODES)}")
        omp = retro.get("omp_threads")
        config = cls(
            dataset=dataset,
            source=_resolve(base, raw.get("source"), "."),
            data_dir=_resolve(base, exp.get("data_dir"), f"../../artifacts/experiment/{dataset}"),
            model_dir=_resolve(base, exp.get("model_dir") or retro.get("model_dir"),
                               "../../src/rag_benchmark/techniques/piperag/data/model"),
            variants=variants,
            generators=generators,
            nprobe=int(retro.get("nprobe", 16)),
            max_new_tokens=int(retro.get("max_new_tokens", 64)),
            index_type=str(retro.get("index_type") or "auto"),
            pq_m=int(retro.get("pq_m", 64)),
            omp_threads=None if omp in (None, "") else int(omp),
            export_neighbours=int(exp.get("export_neighbours", 100)),
            paper=bool(exp.get("paper", False)),
            holdout_fraction=float(paper.get("holdout_fraction", 0.10)),
            seed=int(paper.get("seed", 42)),
            perplexity_modes=modes,
            perplexity_max_len=int(exp.get("perplexity_max_len", 1024)),
            perplexity_batch_size=int(paper.get("max_eval_batch_size") or exp.get("perplexity_batch_size") or 8),
            device=exp.get("device") or None,
            evaluation_split=str((raw.get("evaluation") or {}).get("split") or "test").casefold(),
            raw=raw,
        )
        if not config.source.exists():
            raise FileNotFoundError(f"Dataset source not found: {config.source}")
        if config.export_neighbours < 10:
            raise ValueError("experiment.export_neighbours must be at least 10")
        if config.perplexity_max_len % CHUNK_SIZE:
            raise ValueError("experiment.perplexity_max_len must be a multiple of 64")
        return config

    @property
    def total_length(self) -> int:
        return CHUNK_SIZE + self.max_new_tokens

    def variant(self, name: str) -> Variant:
        for item in self.variants:
            if item.name == name:
                return item
        raise ValueError(f"Unknown variant {name!r}; configured: {[v.name for v in self.variants]}")

    def public_dict(self) -> dict[str, Any]:
        value = {key: getattr(self, key) for key in (
            "dataset", "nprobe", "max_new_tokens", "index_type", "pq_m", "omp_threads", "export_neighbours",
            "paper", "holdout_fraction", "seed", "perplexity_modes", "perplexity_max_len",
            "perplexity_batch_size", "device", "evaluation_split", "generators")}
        value.update({"source": str(self.source), "data_dir": str(self.data_dir), "model_dir": str(self.model_dir),
                      "variants": [asdict(v) for v in self.variants], "total_length": self.total_length,
                      "chunk_size": CHUNK_SIZE, "num_neighbours": NUM_NEIGHBOURS,
                      "continuation_chunks": CONTINUATION_CHUNKS,
                      "encoders": {v.encoder: ENCODERS[v.encoder].public_dict() for v in self.variants}})
        value["perplexity_modes"] = list(value["perplexity_modes"])
        value["generators"] = list(value["generators"])
        return value
