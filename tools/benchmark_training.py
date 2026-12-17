"""Time the existing training loop on a disposable, memory-mapped token stream."""

import argparse
import json
import math
import platform
import sys
import tempfile
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "cs336_basics")]
from cs336_basics.data_loading import data_loading
from model_layer import create_model, create_optimizer
from train_step import train_step

CONFIG = dict(vocab_size=10000, context_length=256, num_layers=4, d_model=512,
              num_heads=16, d_ff=1344, max_lr=3e-4, min_lr=3e-5, warmup_steps=2000,
              total_steps=80000, weight_decay=0.01, max_grad_norm=1.0, eps=1e-8,
              betas=(0.9, 0.999), gradient_accumulation_steps=1)
SEED = 42


def measure(batch, data, opts):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    args = SimpleNamespace(**CONFIG, batch_size=batch, device=opts.device)
    effective = opts.effective_batch or batch
    args.gradient_accumulation_steps = effective // batch
    model = create_model(args, args.device).train()
    optimizer = create_optimizer(model, args)
    cuda = args.device == "cuda"
    sync = torch.cuda.synchronize if cuda else lambda: None
    for i in range(opts.warmup):
        train_step(i, model, optimizer, data, args)
    sync()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    steps = []
    losses = []
    for i in range(opts.steps):
        start = perf_counter()
        result = train_step(i + opts.warmup, model, optimizer, data, args)
        sync()
        steps.append((perf_counter() - start) * 1000)
        if not math.isfinite(result["loss"]):
            raise ValueError("Non-finite loss")
        losses.append(result["loss"])
    peak = torch.cuda.max_memory_allocated() if cuda else None

    # Sample the same sequence of windows in isolation, including device copies.
    np.random.seed(SEED)
    loads = []
    for i in range(opts.warmup + opts.steps):
        start = perf_counter()
        for _ in range(args.gradient_accumulation_steps):
            inputs, targets = data_loading(data, batch, args.context_length, args.device)
            del inputs, targets
        sync()
        if i >= opts.warmup:
            loads.append((perf_counter() - start) * 1000)
    return dict(batch=batch, parameters=sum(p.numel() for p in model.parameters()),
                accumulation_steps=args.gradient_accumulation_steps, losses=losses,
                tokens_per_second=round(effective * args.context_length * opts.steps * 1000 / sum(steps)),
                median_step_ms=round(float(np.median(steps)), 3),
                median_load_ms=round(float(np.median(loads)), 3),
                peak_allocated_bytes=peak,
                step_ms=[round(t, 5) for t in steps], load_ms=[round(t, 5) for t in loads])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 4, 8, 16])
    parser.add_argument("--effective-batch", type=int, help="Sequences per optimizer update via accumulation")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--steps", type=int, default=30)
    opts = parser.parse_args()
    if min(*opts.batches, opts.steps, opts.warmup) < 1:
        parser.error("Batch sizes, steps and warm-up must be positive.")
    if opts.effective_batch is not None and (
        opts.effective_batch < 1 or any(opts.effective_batch % b for b in opts.batches)
    ):
        parser.error("Effective batch must be a positive multiple of each microbatch size.")
    if opts.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use --device cpu for a CPU smoke check.")
    torch.set_num_threads(2)
    report = dict(config=CONFIG, seed=SEED, options=vars(opts), torch=torch.__version__,
                  python=platform.python_version(), numpy=np.__version__, system=platform.release(),
                  device=torch.cuda.get_device_name() if opts.device == "cuda" else "cpu",
                  cuda=torch.version.cuda, precision=torch.get_float32_matmul_precision(),
                  threads=torch.get_num_threads(), results=[])
    if opts.effective_batch is not None:
        # The accumulation count varies by row for a fixed update size.
        report["config"] = {k: v for k, v in CONFIG.items() if k != "gradient_accumulation_steps"}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "synthetic.npy"
        tokens = np.random.default_rng(SEED).integers(0, CONFIG["vocab_size"], size=2**21, dtype=np.uint16)
        np.save(path, tokens)
        data = np.load(path, mmap_mode="r")
        for batch in opts.batches:
            report["results"].append(measure(batch, data, opts))
        del data
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
