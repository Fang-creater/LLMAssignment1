"""Compare independent training and resume interpreters on small, deterministic runs."""

import argparse
import contextlib
import io
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (11, 23, 42, 61, 83)
TOTAL = 12
INTERVAL = 4


def worker(directory, device, resume):
    sys.path[:0] = [str(ROOT), str(ROOT / "cs336_basics")]
    import numpy as np
    import torch

    import train_loop
    from cs336_basics.checkpointing import read_checkpoint

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    tokens = directory / "tokens.npy"
    if not resume:
        np.save(tokens, np.random.default_rng(50).integers(0, 64, 4096, dtype=np.int32))

    def run(seed, start):
        ref = directory / f"seed-{seed}-0"
        folder = directory / f"seed-{seed}-{start}"
        argv = [
            "train_loop.py",
            "--train_data",
            str(tokens),
            "--val_data",
            str(tokens),
            "--device",
            device,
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
            "--gradient_accumulation_steps",
            "2",
            "--total_steps",
            str(TOTAL),
            "--warmup_steps",
            "2",
            "--seed",
            str(seed),
            "--save_interval",
            str(INTERVAL),
            "--log_interval",
            "1",
            "--eval_interval",
            "3",
            "--eval_batches",
            "2",
            "--checkpoint_dir",
            str(folder),
            "--log_dir",
            str(folder),
        ]
        if start:
            argv += ["--resume_from", str(ref / f"ckpt_step_{start}.pt")]
        # Observe the sampler's actual offsets without advancing any RNG.
        offsets = []
        sample = np.random.randint

        def observe(*args, **kwargs):
            indices = sample(*args, **kwargs)
            offsets.extend(indices.tolist())
            return indices

        with (
            patch.object(sys, "argv", argv),
            patch.object(np.random, "randint", observe),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            train_loop.main()
        if not start:
            (folder / "windows.json").write_text(json.dumps(offsets))
            return

        def events(path):
            lines = (path / "exp_default.jsonl").read_text().splitlines()
            fields = ("step", "split", "loss", "lr", "val_loss")
            return [tuple(row[k] for k in fields) for row in map(json.loads, lines) if row["step"] >= start]

        expected, actual = events(ref), events(folder)
        if [step for step, split, *_ in actual if split == "train"] != list(range(start, TOTAL)):
            raise AssertionError(f"Missing or duplicated update after {start}")
        if actual != expected:
            raise AssertionError(f"Different training or evaluation event at seed {seed}, start {start}")
        # Both train and validation consume two batches of two random windows per logged event.
        span = 4 * len(expected)
        if len(offsets) != span or offsets != json.loads((ref / "windows.json").read_text())[-span:]:
            raise AssertionError("Sampler diverged")
        final = f"ckpt_step_{TOTAL}.pt"
        left, right = read_checkpoint(ref / final), read_checkpoint(folder / final)
        # Non-tensor RNG metadata includes Python tuples and the NumPy generator name.
        left_rng, right_rng = (x["training"]["rng"] for x in (left, right))
        for key in ("python", "numpy"):
            if left_rng.pop(key) != right_rng.pop(key):
                raise AssertionError(f"{key} RNG state diverged")
        torch.testing.assert_close(right, left, rtol=0, atol=0)
        return dict(
            seed=seed,
            next_step=start,
            train_steps=TOTAL - start,
            evaluations=len(expected) - TOTAL + start,
            windows=span,
            exact_trace=True,
            exact_final_checkpoint=True,
        )

    results = []
    for seed in SEEDS:
        for start in (INTERVAL, 2 * INTERVAL) if resume else (0,):
            results.append(run(seed, start))
    if resume:
        report = dict(
            device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
            python=platform.python_version(),
            torch=torch.__version__,
            numpy=np.__version__,
            updates=TOTAL,
            interval=INTERVAL,
            accumulation=2,
            eval_interval=3,
            results=results,
        )
        print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--phase", choices=["save", "resume"], help=argparse.SUPPRESS)
    parser.add_argument("--folder", type=Path, help=argparse.SUPPRESS)
    opts = parser.parse_args()
    if opts.phase:
        worker(opts.folder, opts.device, opts.phase == "resume")
        return
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONDONTWRITEBYTECODE="1")
    with tempfile.TemporaryDirectory() as tmp:
        # The writer exits before any recovered model is constructed.
        cmd = [sys.executable, str(Path(__file__).resolve()), "--device", opts.device, "--folder", tmp, "--phase"]
        subprocess.run([*cmd, "save"], env=env, check=True)
        out = subprocess.check_output([*cmd, "resume"], env=env, text=True)
    if opts.output:
        opts.output.write_text(out, encoding="utf-8")
    else:
        print(out, end="")


if __name__ == "__main__":
    main()
