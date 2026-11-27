from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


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
