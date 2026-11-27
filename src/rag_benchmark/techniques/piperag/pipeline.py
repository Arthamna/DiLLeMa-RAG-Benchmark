from __future__ import annotations

from ..retro.pipeline import RetroPipeline


class PipeRagPipeline(RetroPipeline):
    """Same replay adapter; answers come from upstream ``--use-stale 1``."""

    name = "piperag"
