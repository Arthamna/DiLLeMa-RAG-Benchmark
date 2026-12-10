"""Paired comparison of two technique runs (PLAN.md §4 and the §6 thresholds).

Pass criterion (decided, PLAN.md §6.1), per evaluation group:

* lower bound of the 95% paired-bootstrap CI of BLEU(candidate) / BLEU(baseline) >= ``min_ratio`` (0.9),
  for BLEU raw and BLEU content, and
* latency p50(candidate) < p50(baseline); a one-sided Wilcoxon signed-rank test is reported alongside.

Corpus BLEU is recomputed from per-question sacreBLEU sufficient statistics, with the
same reference streams and content normalisation as ``shared.metrics.bleu_variant``,
so the full-sample score equals the one in ``metrics.json``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from ...shared.metrics import (
    _answer_scores, _percentile, _reference_streams, answer_contains, normalize_content, read_predictions,
)


def _groups(records: list[dict]) -> dict[str, list[dict]]:
    """Same groups ``shared.metrics.summarize`` reports (UniQA: the strict per-language groups)."""

    datasets = {str(row.get("dataset")) for row in records}
    if datasets == {"nq_open"}:
        return {"nq_open": records,
                "answer_in_corpus": [r for r in records if r.get("diagnostics", {}).get("answer_in_corpus")]}
    if datasets == {"uniqa"}:
        return {f"uniqa_{lang}": [r for r in records if r.get("language") == lang] for lang in ("en", "it")}
    if len(datasets) != 1:
        raise ValueError(f"expected one dataset, got {sorted(datasets)}")
    return {datasets.pop(): records}


def _bleu_stats(records: list[dict], content_only: bool) -> np.ndarray:
    from sacrebleu.metrics import BLEU

    transform = normalize_content if content_only else (lambda text: text or "")
    metric = BLEU(lowercase=False, tokenize="13a", effective_order=False)
    hypotheses = [transform(str(row.get("prediction") or "")) for row in records]
    stats = metric._extract_corpus_statistics(hypotheses, _reference_streams(records, transform))
    return np.asarray(stats, dtype=np.float64)


def _bleu(stats: np.ndarray) -> float:
    from sacrebleu.metrics import BLEU

    metric = BLEU(lowercase=False, tokenize="13a", effective_order=False)
    return float(metric._compute_score_from_stats([float(v) for v in stats.sum(axis=0)]).score)


def _ci(values: np.ndarray) -> dict[str, float | None]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {"low": None, "high": None, "finite_samples": 0}
    return {"low": float(np.percentile(finite, 2.5)), "high": float(np.percentile(finite, 97.5)),
            "finite_samples": int(finite.size)}


def _latency(rows: list[dict]) -> np.ndarray:
    return np.asarray([float(row.get("latency_ms") or 0.0) for row in rows], dtype=np.float64)


def _pair(baseline: list[dict], candidate: list[dict]) -> tuple[list[dict], list[dict], dict[str, int]]:
    by_id = {row["id"]: row for row in candidate}
    base = [row for row in baseline if row["id"] in by_id]
    cand = [by_id[row["id"]] for row in base]
    for left, right in zip(base, cand):
        if left.get("question") != right.get("question"):
            raise ValueError(f"question text differs for id {left['id']}")
    return base, cand, {"baseline": len(baseline), "candidate": len(candidate), "paired": len(base)}


def compare_group(base: list[dict], cand: list[dict], samples: int = 1000, seed: int = 42,
                  min_ratio: float = 0.9) -> dict[str, Any]:
    from scipy.stats import wilcoxon

    n = len(base)
    if n == 0:
        return {"paired": 0, "pass": False, "reason": "no paired questions"}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n, size=(samples, n))
    result: dict[str, Any] = {"paired": n}
    passes = []
    for name, content in (("BLEU_raw", False), ("BLEU_content", True)):
        sb, sc = _bleu_stats(base, content), _bleu_stats(cand, content)
        full_b, full_c = _bleu(sb), _bleu(sc)
        ratios = np.empty(samples)
        diffs = np.empty(samples)
        for i, idx in enumerate(draws):
            b, c = _bleu(sb[idx]), _bleu(sc[idx])
            ratios[i] = c / b if b > 0 else (math.inf if c > 0 else math.nan)
            diffs[i] = c - b
        ci = _ci(ratios)
        ok = ci["low"] is not None and ci["low"] >= min_ratio
        passes.append(ok)
        result[name] = {"baseline": full_b, "candidate": full_c,
                        "ratio": (full_c / full_b) if full_b > 0 else None,
                        "ratio_ci95": ci, "diff_ci95": _ci(diffs), "pass": ok}
    for name, fn in (("token_f1", lambda r: _answer_scores(r)[1]), ("answer_contains", answer_contains)):
        vb = np.asarray([fn(r) for r in base]); vc = np.asarray([fn(r) for r in cand])
        diffs = np.asarray([(vc[idx] - vb[idx]).mean() for idx in draws])
        result[name] = {"baseline": float(vb.mean()), "candidate": float(vc.mean()), "diff_ci95": _ci(diffs)}
    lb, lc = _latency(base), _latency(cand)
    p50_b, p50_c = _percentile(lb.tolist(), 0.5), _percentile(lc.tolist(), 0.5)
    try:
        test = wilcoxon(lc, lb, alternative="less")
        wil = {"statistic": float(test.statistic), "p_value": float(test.pvalue), "alternative": "candidate < baseline"}
    except ValueError as exc:  # all differences zero
        wil = {"error": str(exc)}
    latency_ok = p50_c < p50_b
    result["latency_ms"] = {
        "baseline": {"mean": float(lb.mean()), "p50": p50_b, "p95": _percentile(lb.tolist(), 0.95)},
        "candidate": {"mean": float(lc.mean()), "p50": p50_c, "p95": _percentile(lc.tolist(), 0.95)},
        "p50_speedup": (p50_b / p50_c) if p50_c > 0 else None,
        "wilcoxon": wil, "pass": latency_ok,
    }
    result["pass"] = bool(all(passes) and latency_ok)
    result["criterion"] = f"BLEU raw & content ratio CI95 low >= {min_ratio} and latency p50 candidate < baseline"
    return result


def compare_runs(baseline: Path, candidate: Path, samples: int = 1000, seed: int = 42,
                 min_ratio: float = 0.9) -> dict[str, Any]:
    def load(path: Path) -> list[dict]:
        path = Path(path)
        file = path / "predictions.jsonl" if path.is_dir() else path
        if not file.is_file():
            parent = path if path.is_dir() else path.parent
            found = sorted(str(p.parent) for p in parent.glob("*/predictions.jsonl")) if parent.is_dir() else []
            hint = (f"; technique folders in {parent}: {found}" if found
                    else f"; {parent} has no technique folders (was this run executed and did it finish?)")
            raise FileNotFoundError(f"no predictions.jsonl at {file}{hint}")
        return read_predictions(file)

    base_all, cand_all = load(baseline), load(candidate)
    base_groups, cand_groups = _groups(base_all), _groups(cand_all)
    report: dict[str, Any] = {"baseline": str(baseline), "candidate": str(candidate), "samples": samples,
                              "seed": seed, "min_ratio": min_ratio, "groups": {}}
    for group, rows in base_groups.items():
        base, cand, counts = _pair(rows, cand_groups.get(group, []))
        report["groups"][group] = {"counts": counts, **compare_group(base, cand, samples, seed, min_ratio)}
    techniques = {str(r.get("technique")) for r in base_all} | {str(r.get("technique")) for r in cand_all}
    report["techniques"] = sorted(techniques)
    fingerprints = ({r.get("model_fingerprint") for r in base_all}, {r.get("model_fingerprint") for r in cand_all})
    report["same_generator_fingerprint"] = fingerprints[0] == fingerprints[1]
    report["pass_all_groups"] = all(g.get("pass") for g in report["groups"].values())
    return report
