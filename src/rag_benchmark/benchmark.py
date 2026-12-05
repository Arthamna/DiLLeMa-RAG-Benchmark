from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import tempfile
from dataclasses import asdict, dataclass, replace
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import yaml

from .shared.artifacts import _corpus_fingerprint, _now
from .shared.config import GenerationSpec
from .shared.datasets import DATASETS, dataset_task, load_dataset
from .shared.device import release_cuda_memory
from .shared.metrics import read_predictions, summarize, write_json
from .techniques.dillema.config import PipelineConfig
from .techniques.dillema.perplexity import LMEvaluationConfig, run_lm_evaluate
from .techniques.dillema.runner import run_evaluate as evaluate_dillema
from .techniques.dillema.runner import run_index as index_dillema
from .techniques.piperag.config import PipeRagConfig
from .techniques.piperag.config import PaperEvaluationConfig, RetroConfig
from .techniques.piperag.runner import run_evaluate as evaluate_retro
from .techniques.piperag.runner import run_index as index_retro
from .techniques.piperag.runner import run_paper_evaluation

DEFAULT_TECHNIQUES = ("dillema", "retro", "piperag")
TECHNIQUE_GROUPS = ("dillema", "retro", "piperag")
SHARED_GENERATOR_GROUPS = frozenset({"dillema"})
LOGGER = logging.getLogger(__name__)


def parse_techniques(value) -> tuple[str, ...] | None:
    if value is None:
        return None
    items = value.split(",") if isinstance(value, str) else list(value)
    requested = {str(item).strip().casefold() for item in items if str(item).strip()}
    unknown = requested - set(TECHNIQUE_GROUPS)
    if unknown or not requested:
        raise ValueError(f"techniques must be a comma-separated subset of: {', '.join(TECHNIQUE_GROUPS)}")
    return tuple(name for name in TECHNIQUE_GROUPS if name in requested)


def _resolved(base: Path, value: Any, field: str, default: str | None = None) -> Path:
    raw = str(value or default or "").strip()
    if not raw:
        raise ValueError(f"Missing required configuration: {field}")
    path = Path(raw).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def _lm_evaluation_raw(raw: dict) -> dict:
    """lm_evaluation with latency.runs taken from paper_evaluation.latency_runs when it is null.

    DiLLeMa then times as many runs as RETRO/PipeRAG, also when it runs alone.
    """

    value = dict(raw.get("lm_evaluation") or {})
    latency = dict(value.get("latency") or {})
    if not latency.get("runs"):
        latency["runs"] = int((raw.get("paper_evaluation") or {}).get("latency_runs", 5))
    value["latency"] = latency
    return value


@dataclass(frozen=True, slots=True)
class ExperimentSpec:
    dataset: str
    source: Path
    index_root: Path
    evaluation_split: str
    candidates: int
    generator: GenerationSpec | None
    retro: RetroConfig | None
    piperag: PipeRagConfig | None
    paper: PaperEvaluationConfig
    techniques: tuple[str, ...] = DEFAULT_TECHNIQUES
    task: str = "qa"
    lm_evaluation: LMEvaluationConfig = LMEvaluationConfig()
    dataset_options: dict[str, Any] | None = None

    @classmethod
    def load(cls, path: Path, techniques=None) -> "ExperimentSpec":
        requested = parse_techniques(techniques)
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        dataset = str(raw.get("dataset") or "").casefold()
        if dataset not in DATASETS:
            raise ValueError(f"dataset must be one of: {', '.join(DATASETS)}")
        task = dataset_task(dataset)
        declared_task = str(raw.get("task") or task).strip().casefold()
        if declared_task != task:
            raise ValueError(f"dataset {dataset} uses task: {task}, not {declared_task}")
        base = path.resolve().parent
        configured = raw.get("techniques")
        selected = requested or parse_techniques(DEFAULT_TECHNIQUES if configured is None else configured)
        remote_selected = bool({"retro", "piperag"} & set(selected))
        generator = (GenerationSpec.from_dict(raw.get("generator") or {})
                     if SHARED_GENERATOR_GROUPS & set(selected) else None)
        retro = RetroConfig.from_dict(raw.get("retro") or {}, base) if remote_selected else None
        piperag = PipeRagConfig.from_dict(raw.get("piperag") or {}) if "piperag" in selected else None
        evaluation = raw.get("evaluation") or {}
        retrieval = raw.get("retrieval") or {}
        return cls(
            dataset=dataset,
            source=_resolved(base, raw.get("source"), "source"),
            index_root=_resolved(base, raw.get("index_root"), "index_root", "../../artifacts/indexes"),
            evaluation_split=str(evaluation.get("split") or "test").strip().casefold(),
            candidates=int(retrieval.get("candidates", 40)),
            generator=generator,
            retro=retro,
            piperag=piperag,
            paper=PaperEvaluationConfig.from_dict((raw.get("paper_evaluation") or {}) if remote_selected else {}),
            techniques=selected,
            task=task,
            lm_evaluation=LMEvaluationConfig.from_dict(_lm_evaluation_raw(raw)),
            dataset_options=dict(raw.get("dataset_options") or {}),
        ).validate()

    def validate(self) -> "ExperimentSpec":
        if not self.source.exists():
            raise FileNotFoundError(f"Dataset source not found: {self.source}")
        if self.evaluation_split not in {"test", "all"}:
            raise ValueError("evaluation.split must be test or all")
        if self.candidates <= 0:
            raise ValueError("retrieval.candidates must be positive")
        if self.generator is not None:
            if self.generator.max_tokens != 128:
                raise ValueError("Official benchmark requires generator.max_tokens=128")
            if self.generator.backend == "huggingface":
                model = Path(self.generator.model).expanduser()
                if not model.is_absolute() or not (model / "config.json").is_file():
                    raise FileNotFoundError(f"Hugging Face snapshot config not found: {model / 'config.json'}")
        if {"retro", "piperag"} & set(self.techniques) and self.retro is None:
            raise ValueError("RETRO/PipeRAG require retro configuration")
        if "piperag" in self.techniques and self.piperag is None:
            raise ValueError("PipeRAG requires piperag configuration")
        if self.task == "lm" and self.generator is not None and self.generator.backend != "huggingface":
            raise ValueError("DiLLeMa perplexity (task: lm) needs a local Hugging Face generator (generator.active: qwen)")
        self._validate_source_manifest()
        return self

    def _validate_source_manifest(self) -> None:
        """Check that the downloaded data matches dataset_options (for example the NQ-open corpus)."""

        expected = (self.dataset_options or {}).get("corpus")
        if not expected:
            return
        manifest_path = self.source / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing {manifest_path}; run scripts/download_datasets.py first")
        actual = json.loads(manifest_path.read_text(encoding="utf-8")).get("corpus_strategy")
        if actual != expected:
            raise ValueError(
                f"dataset_options.corpus is {expected!r} but {manifest_path} was built with {actual!r}; "
                "re-run scripts/download_datasets.py with the matching configs/datasets.yaml"
            )

    def public_dict(self) -> dict[str, Any]:
        result = {
            "dataset": self.dataset, "task": self.task, "source": str(self.source), "index_root": str(self.index_root),
            "evaluation": {"split": self.evaluation_split}, "retrieval": {"candidates": self.candidates},
            "generator": self.generator.public_dict() if self.generator else None,
            "retro": self.retro.public_dict() if self.retro else None,
            "piperag": self.piperag.public_dict() if self.piperag else None,
            "paper_evaluation": asdict(self.paper), "techniques": list(self.techniques),
        }
        if self.task == "lm":
            result["lm_evaluation"] = self.lm_evaluation.public_dict()
        if self.dataset_options:
            result["dataset_options"] = dict(self.dataset_options)
        return result

    def fingerprint(self) -> str:
        payload = json.dumps(self.public_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()

    def index_fingerprint(self) -> str:
        pipeline = asdict(PipelineConfig.from_env())
        payload = {
            "dataset": self.dataset, "source": str(self.source), "retrieval_candidates": self.candidates,
            "chunking": {key: pipeline[key] for key in (
                "chunk_size", "chunk_overlap", "min_chunk_chars", "parent_window_chars",
                "embedding_model", "reranker_model",
            )},
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _dillema_index_root(spec: ExperimentSpec) -> Path:
    return spec.index_root / "dillema" / spec.index_fingerprint()[:16]


def _gpu_lock_root() -> Path:
    # A namespace-specific index root must not create an independent GPU lease.
    return Path(tempfile.gettempdir()) / f"rag-benchmark-{os.getuid()}"


@contextmanager
def _gpu_lease(root: Path, output: Path):
    """Prevent concurrent benchmark processes from oversubscribing one GPU."""

    import fcntl  # Linux only; imported here so the module also imports on Windows for tests.

    root.mkdir(parents=True, exist_ok=True)
    path = root / ".benchmark-gpu.lock"
    handle = path.open("a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            handle.seek(0)
            owner = handle.read().strip() or "unknown process"
            raise RuntimeError(f"GPU benchmark is already active ({owner}); wait for it or stop that process") from exc
        handle.seek(0)
        handle.truncate()
        handle.write(f"pid={os.getpid()} output={output.resolve()}\n")
        handle.flush()
        yield
    finally:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


def _leaderboard_rows(reports: dict[str, dict]) -> list[dict[str, Any]]:
    rows = []
    for technique, report in reports.items():
        if report.get("status") == "failed":
            continue
        if report.get("task") == "lm":
            continue
        if report["dataset"] == "its":
            groups = {"id": report["its"]}
        elif report["dataset"] == "uniqa":
            groups = {"en": report["strict"]["en"], "it": report["strict"]["it"]}
        else:
            groups = {"en": report[report["dataset"]]}
            if "answer_in_corpus" in report:
                groups["en_answer_in_corpus"] = report["answer_in_corpus"]
        for language, group in groups.items():
            retrieval = group["retrieval"]
            rows.append({
                "technique": technique, "language": language,
                "BLEU_raw": group["BLEU_raw"]["score"], "BLEU_content": group["BLEU_content"]["score"],
                "exact_match": group["exact_match"], "token_f1": group["token_f1"],
                "answer_contains": group.get("answer_contains"), "short_answer_em": group.get("short_answer_em"),
                "short_answer_f1": group.get("short_answer_f1"),
                "recall_at_1": retrieval["recall_at_1"], "recall_at_5": retrieval["recall_at_5"],
                "recall_at_10": retrieval["recall_at_10"], "mrr_at_10": retrieval["mrr_at_10"],
                "ndcg_at_10": retrieval["ndcg_at_10"],
                "latency_mean_ms": group["latency_ms"]["end_to_end"]["mean"],
                "latency_p50_ms": group["latency_ms"]["end_to_end"]["p50"],
                "latency_p95_ms": group["latency_ms"]["end_to_end"]["p95"], "error_rate": group["error_rate"],
            })
    return rows


def _write_leaderboard(output: Path, reports: dict[str, dict]) -> None:
    rows = _leaderboard_rows(reports)
    write_json(output / "leaderboard.json", rows)
    with (output / "leaderboard.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["technique"])
        writer.writeheader()
        writer.writerows(rows)


LM_LEADERBOARD_FIELDS = ["technique", "setting", "perplexity", "bits_per_byte", "latency_ms",
                         "latency_per_token_ms", "tokenizer"]
LATENCY_FIELDS = ["technique", "setting", "seq_len", "retrieval_interval", "staleness", "runs",
                  "latency_ms", "latency_per_token_ms", "retrieval_ms_mean", "generation_ms_per_token_mean",
                  "tokenizer"]


def _lm_leaderboard_rows(reports: dict[str, dict]) -> list[dict[str, Any]]:
    rows = []
    for technique, report in reports.items():
        if technique == "dillema":
            latency = report.get("latency") or {}
            for mode, summary in report.get("modes", {}).items():
                timed = mode == "retrieval"
                rows.append({"technique": technique, "setting": mode, "perplexity": summary["perplexity"],
                             "bits_per_byte": summary["bits_per_byte"],
                             "latency_ms": latency.get("latency_ms") if timed else None,
                             "latency_per_token_ms": latency.get("latency_per_token_ms") if timed else None,
                             "tokenizer": "generator"})
        else:
            for setting in ("headline", "best"):
                row = report.get(setting)
                if row:
                    rows.append({"technique": technique,
                                 "setting": f"{setting} nprobe={row['nprobe']} interval={row['retrieval_interval']}",
                                 "perplexity": row["perplexity"], "bits_per_byte": row["bits_per_byte_estimate"],
                                 "latency_ms": row.get("latency_ms"),
                                 "latency_per_token_ms": row.get("latency_per_token_ms"),
                                 "tokenizer": "T5 (RETRO)"})
    return rows


def _latency_rows(reports: dict[str, dict], nprobe) -> list[dict[str, Any]]:
    """End-to-end latency with one protocol: seq_len tokens, retrieval every interval tokens, batch 1."""

    rows = []
    for technique, report in reports.items():
        if technique == "dillema":
            latency = report.get("latency")
            if latency:
                rows.append({key: latency.get(key) for key in LATENCY_FIELDS}
                            | {"technique": "dillema", "setting": "sequential retrieval"})
            continue
        for row in report.get("grid") or []:
            headline = str((report.get("headline") or {}).get("nprobe", nprobe))
            if row.get("latency_ms") is None or str(row.get("nprobe")) not in {headline, "dynamic"}:
                continue
            rows.append({
                "technique": technique, "setting": f"nprobe={row['nprobe']}", "seq_len": row.get("seq_len"),
                "retrieval_interval": row.get("retrieval_interval"), "staleness": row.get("staleness"),
                "runs": None, "latency_ms": row["latency_ms"],
                "latency_per_token_ms": row.get("latency_per_token_ms"), "retrieval_ms_mean": None,
                "generation_ms_per_token_mean": None, "tokenizer": "T5 (RETRO)",
            })
    return rows


def _write_lm_leaderboard(output: Path, nprobe=None) -> None:
    reports = {}
    for technique in TECHNIQUE_GROUPS:
        path = output / technique / "metrics.json"
        if path.is_file():
            reports[technique] = json.loads(path.read_text(encoding="utf-8"))
    rows = _lm_leaderboard_rows(reports)
    write_json(output / "leaderboard.json", rows)
    with (output / "leaderboard.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=LM_LEADERBOARD_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    latency = _latency_rows(reports, nprobe)
    write_json(output / "latency_comparison.json", latency)
    with (output / "latency_comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=LATENCY_FIELDS)
        writer.writeheader()
        writer.writerows(latency)


def _evaluate_lm(spec: ExperimentSpec, output: Path, remote: tuple[str, ...], bundle) -> dict[str, Any]:
    """Perplexity on eval.jsonl: DiLLeMa with its own retriever, RETRO/PipeRAG with upstream scripts."""

    result: dict[str, Any] = {"reports": {}}
    if "dillema" in spec.techniques:
        from transformers import AutoTokenizer

        generator = spec.generator
        result["reports"]["dillema"] = run_lm_evaluate(
            spec.dataset, _dillema_index_root(spec), output / "dillema", spec.source,
            runtime_factory=generator.runtime,
            tokenizer_factory=lambda: AutoTokenizer.from_pretrained(
                generator.model, trust_remote_code=generator.trust_remote_code),
            model_fingerprint=generator.fingerprint(),
            pipeline_config=replace(PipelineConfig.from_env(), retrieval_candidates=spec.candidates),
            lm_config=spec.lm_evaluation,
            bundle=bundle,
            latency_runs=spec.paper.latency_runs,
        )
    if remote:
        result["paper"] = run_paper_evaluation(spec, bundle, output, remote)
        for technique in remote:
            path = output / technique / "metrics.json"
            if path.is_file():
                result["reports"][technique] = json.loads(path.read_text(encoding="utf-8"))
    _write_lm_leaderboard(output, spec.retro.nprobe if spec.retro else None)
    return result


def run_benchmark(config_path: Path, stage: str, output: Path, techniques=None) -> dict[str, Any]:
    spec = ExperimentSpec.load(config_path, techniques)
    with _gpu_lease(_gpu_lock_root(), output):
        return _run_benchmark_locked(spec, stage, output)


def _run_benchmark_locked(spec: ExperimentSpec, stage: str, output: Path) -> dict[str, Any]:
    selected = set(spec.techniques)
    remote = tuple(name for name in ("retro", "piperag") if name in selected)
    bundle = load_dataset(spec.dataset, spec.source)
    corpus_fingerprint = _corpus_fingerprint(bundle.documents)
    output.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {"stage": stage, "techniques": list(spec.techniques), "index": None, "reports": None}
    if stage in {"index", "all"}:
        result["index"] = {}
        if "dillema" in selected:
            result["index"]["dillema"] = index_dillema(
                "dillema", spec.dataset, spec.source, _dillema_index_root(spec),
                pipeline_config=replace(PipelineConfig.from_env(), retrieval_candidates=spec.candidates),
            )
            release_cuda_memory("DiLLeMa indexing phase")
        if remote:
            result["index"]["retro_piperag"] = index_retro(spec, bundle)
    if spec.task == "lm" and stage in {"evaluate", "paper", "all"}:
        lm = _evaluate_lm(spec, output, remote, bundle)
        result["reports"] = lm["reports"]
        if "paper" in lm:
            result["paper"] = lm["paper"]
    elif stage in {"evaluate", "paper", "all"}:
        reports: dict[str, dict] = {}
        if stage == "paper":
            for technique in spec.techniques:
                metrics = output / technique / "metrics.json"
                if not metrics.is_file():
                    raise FileNotFoundError(f"Missing QA results for {technique}; run --stage evaluate first: {metrics}")
                reports[technique] = json.loads(metrics.read_text(encoding="utf-8"))
        elif "dillema" in selected:
            evaluate_dillema(
                "dillema", spec.dataset, _dillema_index_root(spec), output / "dillema",
                spec.source, runtime_factory=spec.generator.runtime,
                model_fingerprint=spec.generator.fingerprint(),
                decoding_config=spec.generator.decoding_dict(), evaluation_split=spec.evaluation_split,
                pipeline_config=replace(PipelineConfig.from_env(), retrieval_candidates=spec.candidates),
            )
            reports["dillema"] = summarize(read_predictions(output / "dillema" / "predictions.jsonl"))
            write_json(output / "dillema" / "metrics.json", reports["dillema"])
        if remote:
            # Upstream PipeRAG scripts run as short-lived container processes, so no
            # GPU state stays resident between phases.
            if stage != "paper":
                reports.update(evaluate_retro(spec, bundle, output, remote))
        _write_leaderboard(output, reports)
        result["reports"] = reports
        if remote:
            result["paper"] = run_paper_evaluation(spec, bundle, output, remote)
    manifest = {
        "schema_version": 3, "created_at": _now(), "stage": stage,
        "experiment_fingerprint": spec.fingerprint(), "corpus_fingerprint": corpus_fingerprint,
        "config": spec.public_dict(),
        "comparability": (
            {"dillema_vs_retro": "cross-model", "retro_vs_piperag": "controlled-same-checkpoint"}
            if remote else {}
        ),
        "result": result,
    }
    write_json(output / "manifest.json", manifest)
    return manifest
