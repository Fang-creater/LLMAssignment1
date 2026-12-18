"""Training checkpoints at optimizer boundaries for one CPU or CUDA device."""

import os
import random
import tempfile
import warnings
from pathlib import Path

import numpy as np
import torch

from cs336_basics.checkpointing import apply_checkpoint, read_checkpoint, save_checkpoint

VERSION = 1


def capture_rng(device: torch.device) -> dict:
    kind, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        # Plain integers keep the archive compatible with torch.load(weights_only=True).
        "numpy": (kind, keys.tolist(), pos, has_gauss, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state: dict, device: torch.device) -> None:
    random.setstate(state["python"])
    kind, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)
    elif (device.type == "cuda") != (state["cuda"] is not None):
        warnings.warn("Checkpoint device changed. Exact replay is not guaranteed.", stacklevel=2)


def save_ckpt(model, optimizer, next_step: int, checkpoint_dir: str | Path) -> Path:
    """Publish a complete file, leaving any previous copy intact on write failure."""
    if next_step < 0:
        raise ValueError("next_step must be non-negative")
    folder = Path(checkpoint_dir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"ckpt_step_{next_step}.pt"
    state = {"version": VERSION, "next_step": next_step, "rng": capture_rng(next(model.parameters()).device)}
    stream = tempfile.NamedTemporaryFile(dir=folder, prefix=".ckpt-", delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            save_checkpoint(model, optimizer, next_step, stream, training=state)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return path


def _legacy_next_step(state: dict, kind: str | None) -> int:
    # Old periodic saves stored the last index. The final save stored the update count.
    iteration = state["iteration"]
    if kind is None:
        # This project's AdamW stores the *next* one-based time index in each slot.
        slots = state["opt_state"]["state"].values()
        counts = {slot.get("t", 0) - 1 for slot in slots}
        if counts == {iteration + 1}:
            kind = "periodic"
        elif counts == {iteration}:
            kind = "final"
    if kind not in {"periodic", "final"}:
        raise ValueError("Ambiguous legacy checkpoint. Specify --legacy_checkpoint periodic or final.")
    warnings.warn(f"Legacy {kind} checkpoint has no RNG state. Exact replay is unavailable.", stacklevel=3)
    return iteration + int(kind == "periodic")


def load_ckpt(model, optimizer, checkpoint_path: str | Path, *, legacy: str | None = None) -> int:
    state = read_checkpoint(checkpoint_path)
    meta = state.get("training")
    if meta is None:
        next_step = _legacy_next_step(state, legacy)
    else:
        if meta["version"] != VERSION:
            raise ValueError(f"Unsupported training checkpoint version {meta['version']}")
        next_step = meta["next_step"]
        if next_step != state["iteration"]:
            raise ValueError("Inconsistent next_step and iteration in checkpoint")
    if type(next_step) is not int or next_step < 0:
        raise ValueError("Invalid checkpoint step")
    apply_checkpoint(state, model, optimizer)
    if meta is not None:
        restore_rng(meta["rng"], next(model.parameters()).device)
    return next_step
