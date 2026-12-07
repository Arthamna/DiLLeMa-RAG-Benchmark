"""Replay adapter: answers are produced in batch by ``runner`` and served per question."""

from __future__ import annotations

from typing import Any

from ...shared.records import TechniqueResult


class ReplayPipeline:
    def __init__(self, name: str, answers: dict[tuple[str, str], dict[str, Any]]):
        self.name = name
        self.answers = answers

    def answer(self, collection: str, question: str) -> TechniqueResult:
        value = self.answers[(collection, question)]
        return TechniqueResult(
            prediction=value["prediction"],
            context=value["context"],
            evidence=list(value.get("evidence") or []),
            diagnostics=value["diagnostics"],
        )
