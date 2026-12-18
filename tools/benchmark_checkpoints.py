"""Matched checkpoint costs on a compact Transformer using the repository's TinyStories sample."""

import argparse
import hashlib
import json
import math
import os
import platform
import random
import sys
import tempfile
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import tokenizers
import torch

# The training CLI uses both package imports and sibling modules.
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "cs336_basics")]
from checkpoint_layer import load_ckpt, save_ckpt  # noqa: E402
from model_layer import create_model, create_optimizer  # noqa: E402
from train_step import train_step  # noqa: E402

CONFIG = dict(
    vocab_size=10000,
    context_length=64,
    d_model=128,
    d_ff=352,
    num_heads=4,
    num_layers=2,
    batch_size=4,
    gradient_accumulation_steps=1,
    max_lr=0.0008,
    min_lr=0.00008,
    warmup_steps=50,
    total_steps=1000,
    weight_decay=0.01,
    max_grad_norm=1.0,
    eps=1e-8,
    betas=(0.9, 0.999),
)
INTERVALS = (50, 100, 200, 500)
# Each block observes no failure, the late failure alone, and both failures.
# Counts are logical updates, shared across all policies and consumed only once.
FAULTS = ((153, 571), (334, 782), (467, 939))
SEED = 42


def read_tokens():
    tokenizer = tokenizers.Tokenizer.from_file(str(ROOT / "data/hf_ts_train_tokenizer/tokenizer.json"))
    text = (ROOT / "tests/fixtures/tinystories_sample_5M.txt").read_text(encoding="utf-8")
    return np.asarray(tokenizer.encode(text).ids, dtype=np.uint16)


def new_state(args):
    model = create_model(args, args.device).train()
    return model, create_optimizer(model, args)


def digest(value):
    """Hash tensor contents, independent of pickle storage IDs and file names."""
    h = hashlib.sha256()

    def visit(x):
        if isinstance(x, dict):
            for k in sorted(x):
                visit(k)
                visit(x[k])
        elif isinstance(x, (list, tuple)):
            for item in x:
                visit(item)
        elif torch.is_tensor(x):
            h.update(str((x.dtype, tuple(x.shape))).encode())
            h.update(x.detach().cpu().contiguous().numpy().tobytes())
        else:
            h.update(repr(x).encode() + b"\0")

    visit(value)
    return h.hexdigest()


def trial(args, data, folder, interval, failures):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    model, opt = new_state(args)
    sync = torch.cuda.synchronize if args.device == "cuda" else lambda: None
    # A fault before the first save restarts from the same initialization.
    latest = save_ckpt(model, opt, 0, folder)
    writes, recoveries, trace = [], [], []
    steps = 0
    completed = 0

    def update(step):
        result = train_step(step, model, opt, data, args)
        loss = result["loss"]
        if not math.isfinite(loss):
            raise ValueError("Non-finite loss")
        return loss, result["lr"]

    sync()
    start = perf_counter()
    while completed < args.total_steps:
        trace.append(update(completed))
        completed += 1
        steps += 1
        if completed % interval == 0 or completed == args.total_steps:
            sync()
            before = perf_counter()
            latest = save_ckpt(model, opt, completed, folder)
            sync()
            writes.append(dict(at=completed, seconds=perf_counter() - before, bytes=latest.stat().st_size))
        if completed in failures:
            sync()
            before = perf_counter()
            del model, opt
            model, opt = new_state(args)
            restart = load_ckpt(model, opt, latest)
            sync()
            loaded = perf_counter()
            if restart != completed // interval * interval:
                raise AssertionError("Unexpected restart boundary")
            for step in range(restart, completed):
                if update(step) != trace[step]:
                    raise AssertionError(f"Different loss or learning rate while replaying step {step}")
                steps += 1
            sync()
            recoveries.append(
                dict(
                    at=completed,
                    restart=restart,
                    repeated=completed - restart,
                    reload_s=loaded - before,
                    replay_s=perf_counter() - loaded,
                )
            )
    sync()
    elapsed = perf_counter() - start
    return dict(
        interval=interval,
        failures=list(failures),
        elapsed_s=elapsed,
        updates=steps,
        parameters=sum(p.numel() for p in model.parameters()),
        writes=writes,
        recoveries=recoveries,
        model_sha256=digest(model.state_dict()),
        optimizer_sha256=digest(opt.state_dict()),
        trace_sha256=digest(trace),
        final_step_loss=trace[-1][0],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--scratch", type=Path, help="Directory for temporary checkpoints, preferably on disk")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file for trial records")
    parser.add_argument("--smoke", action="store_true", help="Exercise the protocol with 12 updates")
    opts = parser.parse_args()
    if opts.output.exists():
        parser.error("Choose a new output path to preserve previous measurements.")
    cuda = opts.device == "cuda"
    if cuda and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Try --device cpu --smoke.")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args = SimpleNamespace(device=opts.device, **CONFIG)
    intervals, faults = INTERVALS, FAULTS
    if opts.smoke:
        args.total_steps, args.warmup_steps = 12, 2
        intervals, faults = (3, 6), ((2, 8),)
    data = read_tokens()
    report = dict(
        config=vars(args),
        seed=SEED,
        smoke=opts.smoke,
        intervals=intervals,
        faults=faults,
        device=torch.cuda.get_device_name() if cuda else "cpu",
        python=platform.python_version(),
        torch=torch.__version__,
        numpy=np.__version__,
        tokenizers=tokenizers.__version__,
        system=platform.release(),
        cuda=torch.version.cuda,
        threads=torch.get_num_threads(),
        precision=torch.get_float32_matmul_precision(),
        tokens=len(data),
        data_sha256=hashlib.sha256(data.tobytes()).hexdigest(),
        results=[],
    )
    opts.output.parent.mkdir(exist_ok=True, parents=True)
    order = random.Random(SEED)
    baseline = None
    with tempfile.TemporaryDirectory(dir=opts.scratch) as tmp:
        directory = Path(tmp)
        # Warm the code paths including save and reload. Discard all warm-up state.
        warm = SimpleNamespace(**vars(args))
        warm.total_steps, warm.warmup_steps = 24, 2
        trial(warm, data, directory / "warm", 10, [17])
        for block, (early, late) in enumerate(faults, 1):
            cases = [(i, f) for i in intervals for f in ([], [late], [early, late])]
            order.shuffle(cases)
            for interval, failures in cases:
                with tempfile.TemporaryDirectory(dir=tmp) as folder:
                    row = trial(args, data, folder, interval, failures)
                hashes = (row["model_sha256"], row["optimizer_sha256"], row["trace_sha256"])
                if baseline is None:
                    baseline = hashes
                if hashes != baseline:
                    raise AssertionError(f"Training diverged at interval {interval}, failures {failures}")
                row["block"] = block
                report["results"].append(row)
                opts.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                print(
                    f"{len(report['results']):2d}  block={block} interval={interval} faults={failures} "
                    f"updates={row['updates']} total={row['elapsed_s']:.3f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
