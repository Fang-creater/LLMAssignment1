"""The assignment API treats iteration as an opaque integer. Training adds metadata here."""

import os
from typing import BinaryIO

import torch

type CheckpointFile = str | os.PathLike[str] | BinaryIO


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: CheckpointFile,
    *,
    training: dict | None = None,
) -> None:
    state = {"model_state": model.state_dict(), "opt_state": optimizer.state_dict(), "iteration": iteration}
    if training is not None:
        state["training"] = training
    torch.save(state, out)


def read_checkpoint(src: CheckpointFile) -> dict:
    return torch.load(src, map_location="cpu", weights_only=True)


def apply_checkpoint(state: dict, model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> int:
    model.load_state_dict(state["model_state"])
    optimizer.load_state_dict(state["opt_state"])
    return state["iteration"]


def load_checkpoint(src: CheckpointFile, model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> int:
    return apply_checkpoint(read_checkpoint(src), model, optimizer)
