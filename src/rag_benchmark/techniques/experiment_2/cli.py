"""``python -m rag_benchmark.techniques.experiment_2`` — RETRO-ICL (PLAN.md).

Stages::

    index       build T5 chunks once, then one FAISS index per variant (same as experiment/)
    evaluate    retro_icl (default): RETRO retrieval + DiLLeMa prompt + generator profile;
                retro / piperag: the RETRO decoder QA (needs model.ckpt); or --retrieval-only
    analyze     paired bootstrap / Wilcoxon of a candidate run against a baseline (PLAN.md §4, §6)
    perplexity  RETRO perplexity on the paper holdout (experiment.paper: true)
    all         index + evaluate (+ perplexity when experiment.paper is true)
    beir        replicate the late chunking paper on BEIR (SciFact, NFCorpus, ...)
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path

from ...shared.datasets import load_dataset
from ...shared.metrics import write_json


def _leaderboard(output: Path, reports: dict[str, dict]) -> None:
    from ...benchmark import _write_leaderboard

    existing = {}
    for path in sorted(output.glob("*/metrics.json")):
        existing[path.parent.name] = json.loads(path.read_text(encoding="utf-8"))
    existing.update(reports)
    _write_leaderboard(output, existing)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m rag_benchmark.techniques.experiment_2", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    for name in ("index", "evaluate", "perplexity", "all"):
        stage = sub.add_parser(name)
        stage.add_argument("--config", type=Path, required=True)
        stage.add_argument("--output", type=Path, required=name != "index")
        stage.add_argument("--variants", help="comma-separated subset of experiment.variants")
        stage.add_argument("--device", help="auto | cpu | cuda | cuda:N (overrides experiment.device)")
        if name in {"index", "all"}:
            stage.add_argument("--force", action="store_true", help="rebuild indexes even when up to date")
        if name in {"evaluate", "all"}:
            stage.add_argument("--generators", help="comma-separated subset of retro_icl,retro,piperag")
            stage.add_argument("--retrieval-only", action="store_true",
                               help="export neighbours only (no RETRO checkpoint needed)")
            stage.add_argument("--limit", type=int, help="first N questions only (smoke tests)")
            stage.add_argument("--generator-profile",
                               help="generator profile for retro_icl (overrides generator.active; e.g. qwen_small)")
            stage.add_argument("--k", help="comma-separated retro_icl k values (overrides retro_icl.k)")
        if name in {"perplexity", "all"}:
            stage.add_argument("--modes", help="comma-separated perplexity modes")
    analyze = sub.add_parser("analyze")
    analyze.add_argument("--baseline", type=Path, required=True, help="technique folder with predictions.jsonl")
    analyze.add_argument("--candidate", type=Path, required=True, help="technique folder with predictions.jsonl")
    analyze.add_argument("--output", type=Path, required=True, help="JSON report path")
    analyze.add_argument("--samples", type=int, default=1000)
    analyze.add_argument("--seed", type=int, default=42)
    analyze.add_argument("--min-ratio", type=float, default=0.9, help="CI lower bound of BLEU ratio to pass")
    beir = sub.add_parser("beir")
    beir.add_argument("--task", action="append", required=True, help="scifact, nfcorpus, fiqa, trec-covid (repeatable)")
    beir.add_argument("--encoder", default="jina-v2-small")
    beir.add_argument("--chunk-size", type=int, default=256)
    beir.add_argument("--macro-size", type=int, default=0, help="0 = no long late chunking (repository default)")
    beir.add_argument("--overlap", type=int, default=256)
    beir.add_argument("--truncate", type=int, default=8192)
    beir.add_argument("--data-dir", type=Path, default=Path("artifacts/experiment/beir"))
    beir.add_argument("--output", type=Path, required=True)
    beir.add_argument("--device")
    return parser


def main(argv: list[str] | None = None) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    if args.stage == "beir":
        from .late_chunking.beir import run_beir

        result = run_beir(args.task, args.encoder, args.chunk_size, args.macro_size, args.overlap, args.truncate,
                          args.data_dir, args.output, args.device)
        print(json.dumps(result, indent=2))
        return result
    if args.stage == "analyze":
        from .analysis import compare_runs

        result = compare_runs(args.baseline, args.candidate, samples=args.samples, seed=args.seed,
                              min_ratio=args.min_ratio)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, result)
        print(json.dumps(result, indent=2))
        return result

    from . import runner
    from .config import ExperimentConfig

    cfg = ExperimentConfig.load(args.config)
    if args.device:
        cfg = replace(cfg, device=args.device)
    names = [item for item in (args.variants or "").split(",") if item]
    variants = [cfg.variant(name) for name in names] if names else list(cfg.variants)
    bundle = load_dataset(cfg.dataset, cfg.source)
    result: dict = {"stage": args.stage, "variants": [v.name for v in variants]}
    if args.stage in {"index", "all"}:
        manifest = runner.run_index(cfg, bundle, variants, force=args.force)
        result["index"] = {key: {k: entry.get(k) for k in ("chunks", "index_type", "seconds", "embedding")}
                           for key, entry in manifest["entries"].items()}
    if args.stage in {"evaluate", "all"}:
        from .config import GENERATORS, RETRO_DECODERS

        generators = tuple(item for item in (args.generators or "").split(",") if item) or cfg.generators
        unknown = set(generators) - set(GENERATORS)
        if unknown:
            raise SystemExit(f"unknown generators {sorted(unknown)}; choose from {GENERATORS}")
        reports = {}
        decoders = tuple(g for g in generators if g in RETRO_DECODERS)
        if decoders or args.retrieval_only:
            reports.update(runner.run_evaluate(cfg, bundle, args.output, variants, decoders,
                                               retrieval_only=args.retrieval_only, limit=args.limit))
        if "retro_icl" in generators and not args.retrieval_only:
            ks = tuple(int(item) for item in (args.k or "").split(",") if item) or None
            reports.update(runner.run_evaluate_icl(cfg, bundle, args.output, variants,
                                                   profile=args.generator_profile, limit=args.limit, ks=ks))
        _leaderboard(args.output, reports)
        result["reports"] = sorted(reports)
    if args.stage == "perplexity" or (args.stage == "all" and cfg.paper and not args.retrieval_only):
        modes = tuple(item for item in (getattr(args, "modes", None) or "").split(",") if item) or cfg.perplexity_modes
        result["perplexity"] = runner.run_perplexity(cfg, args.output, variants, modes)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(args.output / f"experiment-{args.stage}.json", {**result, "config": cfg.public_dict()})
    print(json.dumps({k: v for k, v in result.items() if k != "index"}, indent=2, default=str))
    return result
