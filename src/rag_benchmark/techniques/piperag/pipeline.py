from __future__ import annotations

from typing import Any

from ...shared.records import TechniqueResult


class RetroPipeline:
    """Serves answers that upstream ``qa/generate_answer_using_faiss.py`` already produced.

    Upstream generates a whole question file in one process, so the runner runs it
    in batch and then replays the answers through the benchmark's per-question
    evaluator.
    """

    name = "retro"

    def __init__(self, answers: dict[tuple[str, str], dict[str, Any]]):
        self.answers = answers

    def answer(self, collection: str, question: str) -> TechniqueResult:
        value = self.answers[(collection, question)]
        return TechniqueResult(
            prediction=value["prediction"],
            # Neighbours are chosen inside RetroModelLMHead.generate; the runner rebuilds them
            # from the exported Faiss chunk ids. The marker keeps the record out of "no_evidence".
            context=value["context"],
            evidence=list(value.get("evidence") or []),
            diagnostics=value["diagnostics"],
        )


class PipeRagPipeline(RetroPipeline):
    """Same replay adapter; answers come from upstream ``--use-stale 1``."""

    name = "piperag"
