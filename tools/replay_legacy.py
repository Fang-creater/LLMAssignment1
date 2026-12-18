"""A read-only CPU replay check for LLMAssignment1 at d5fed02.
Run from the Assignment1 directory with its Python environment:
    <project-python> -B /path/to/replay_legacy.py
Uses synthetic data and only writes temporary checkpoints. Experimental controls
change the starting index or NumPy state in memory, leaving repository files intact.
"""

import contextlib
import io
import inspect
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

root = Path.cwd()
sys.path[:0] = [str(root), str(root / "cs336_basics")]
import train_loop as loop  # noqa: E402

if "legacy" in inspect.signature(loop.load_ckpt).parameters:
    raise SystemExit("This diagnostic requires the d5fed02 source directory. See docs/checkpoint_recovery.md.")

STEPS = 12
SEEDS = (11, 23, 42, 61, 83)
SPLITS = (3, 7)  # zero-based step index whose update was already applied
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def run(folder, data, seed, split, checkpoint=None, next_index=False, rng=None):
    args = [
        "train_loop.py",
        "--train_data",
        str(data),
        "--device",
        "cpu",
        "--vocab_size",
        "64",
        "--num_layers",
        "1",
        "--num_heads",
        "2",
        "--context_length",
        "8",
        "--batch_size",
        "2",
        "--d_model",
        "16",
        "--d_ff",
        "32",
        "--total_steps",
        str(STEPS),
        "--warmup_steps",
        "2",
        "--seed",
        str(seed),
        "--save_interval",
        str(split),
        "--log_interval",
        "1",
        "--checkpoint_dir",
        str(folder),
        "--log_dir",
        str(folder),
    ]
    if checkpoint is not None:
        args.extend(["--resume_from", str(checkpoint)])
    trace = []
    snapshots = {}
    load, save, step = loop.load_ckpt, loop.save_ckpt, loop.train_step

    def trace_step(i, *args, **kwargs):
        result = step(i, *args, **kwargs)
        trace.append((i, result["loss"]))
        return result

    def capture(model, optimizer, i, output):
        save(model, optimizer, i, output)
        snapshots[i] = np.random.get_state()

    def restore(*a, **kw):
        start = load(*a, **kw)
        if rng is not None:
            np.random.set_state(rng)
        return start + int(next_index)

    with (
        patch.object(sys, "argv", args),
        patch.object(loop, "train_step", trace_step),
        patch.object(loop, "save_ckpt", capture),
        patch.object(loop, "load_ckpt", restore),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        loop.main()
    state = torch.load(folder / f"ckpt_step_{STEPS}.pt", map_location="cpu", weights_only=True)["model_state"]
    return trace, state, snapshots


def main():
    modes = {
        "original": (False, False),
        "next_index": (True, False),
        "numpy_state": (False, True),
        "both": (True, True),
    }
    rows = []
    with tempfile.TemporaryDirectory(prefix="legacy-replay-") as temp:
        work = Path(temp)
        data = work / "tokens.npy"
        np.save(data, np.random.default_rng(50).integers(0, 64, 4096, dtype=np.int32))
        for seed in SEEDS:
            for split in SPLITS:
                base = work / f"{seed}-{split}"
                trace, expected, states = run(base / "ref", data, seed, split)
                checkpoint = base / "ref" / f"ckpt_step_{split}.pt"
                for name, (advance, restore_rng) in modes.items():
                    suffix, actual, _ = run(
                        base / name, data, seed, split, checkpoint, advance, states[split] if restore_rng else None
                    )
                    delta = max((v - actual[k]).abs().max().item() for k, v in expected.items())
                    rows.append(
                        dict(
                            seed=seed,
                            checkpoint=split,
                            mode=name,
                            resumed_at=suffix[0][0],
                            updates=split + 1 + len(suffix),
                            same_loss_trace=suffix == trace[split + 1 :],
                            same_parameters=all(torch.equal(v, actual[k]) for k, v in expected.items()),
                            max_abs_delta=delta,
                        )
                    )
    print(json.dumps({"torch": torch.__version__, "numpy": np.__version__, "steps": STEPS, "results": rows}))


if __name__ == "__main__":
    main()
