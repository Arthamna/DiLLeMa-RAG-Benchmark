"""Load the RETRO checkpoint without PyTorch Lightning (PORT.md C2).

Upstream loads ``model.ckpt`` with ``RetroModelLMHeadLightning.load_from_checkpoint``
(PL 1.9). The checkpoint's ``state_dict`` holds only the ``RetroModelLMHead``
weights (the torchmetrics states are not persistent), so loading it into the plain
module gives the same parameters.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import torch

from .modeling_retro import RetroConfig, RetroModelLMHead
from .retrieval import Retriever


class RetroForGeneration(RetroModelLMHead):
    """``RetroModelLMHeadLightning`` without Lightning: same ``__init__`` state, no metrics."""

    def __init__(self, config: RetroConfig, retriever: Optional[Retriever] = None, device="cpu", retrieval_interval=64):
        super().__init__(config, retriever=retriever, device=device)
        self.retrieval_interval = retrieval_interval


def load_config(path: Path) -> RetroConfig:
    return RetroConfig(**json.loads(Path(path).read_text(encoding="utf-8")))


def read_state_dict(checkpoint: Path) -> dict[str, torch.Tensor]:
    # Lightning checkpoints contain plain Python objects next to the tensors.
    raw = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    return raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw


def load_retro(
    checkpoint: Path, config: RetroConfig, retriever: Optional[Retriever] = None, device: str = "cpu",
    strict: bool = True,
) -> RetroForGeneration:
    model = RetroForGeneration(config, retriever=retriever, device=device)
    state = read_state_dict(checkpoint)
    model.load_state_dict(state, strict=strict)
    return model.eval()
