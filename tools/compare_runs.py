"""Cross-check the architecture and compare archived validation records by step."""

import json
from statistics import median

from read_logs import ROOT, runs


def validation(path):
    # Some logs contain appended restarts. The study uses the first run only.
    evaluations = {}
    for row in next(runs(ROOT / "data" / path)):
        if row["split"] != "eval":
            continue
        step = row["step"]
        if step in evaluations:
            raise ValueError(f"Duplicate evaluation at step {step} in {path}")
        evaluations[step] = row["val_loss"]
    if not evaluations:
        raise ValueError(f"No validation events in {path}")
    return evaluations


def matched_losses():
    def series(name):
        return validation(f"ablation_nope/{name}/logs/{name}.jsonl")

    rope, nope = series("baseline_rope_lr8e4"), series("nope_lr8e4")
    if rope.keys() != nope.keys():
        raise ValueError("The positional encoding experiments have different evaluation schedules")
    return [(step, rope[step], nope[step]) for step in sorted(rope)]


def parameter_counts(config):
    width = config["d_model"]
    layers = config["num_layers"]
    return {
        "Input embedding and output projection": 2 * config["vocab_size"] * width,
        "Attention projections": layers * 4 * width**2,
        "SwiGLU matrices": layers * 3 * config["d_ff"] * width,
        "RMSNorm scales": (2 * layers + 1) * width,
    }


def profiles(names=("ascending", "descending")):
    reports = []
    for name in names:
        path = ROOT / "docs" / "performance" / f"{name}.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        counts = parameter_counts(report["config"])
        if any(row["parameters"] != sum(counts.values()) for row in report["results"]):
            raise ValueError(f"Model size disagrees with the {name} benchmark")
        reports.append(report)
    up, down = reports
    if up["config"] != down["config"] or up["options"]["batches"] != down["options"]["batches"][::-1]:
        raise ValueError("Expected the same model in opposite batch orders")
    return reports


if __name__ == "__main__":
    reports = profiles()
    parts = parameter_counts(reports[0]["config"])
    for name, count in parts.items():
        print(f"{name:40} {count:>10,}")
    print(f"Total parameters {sum(parts.values()):,}")
    for report in reports:
        rows = {r["batch"]: r for r in report["results"]}
        for key in ("tokens_per_second", "peak_allocated_bytes"):
            print(f"Batch 8 to 16, {key}: {rows[16][key] / rows[8][key] - 1:+.2%}")
    for report in profiles(("fixed_up", "fixed_down")):
        rows = {r["batch"]: r for r in report["results"]}
        if report["options"]["effective_batch"] != 16:
            raise ValueError("Expected 16 sequences per update")
        for key in ("tokens_per_second", "peak_allocated_bytes"):
            print(f"16 x 1 to 4 x 4, {key}: {rows[4][key] / rows[16][key] - 1:+.2%}")
    matched = matched_losses()
    differences = [b - a for _, a, b in matched]
    print(f"Lower loss with RoPE at {sum(d > 0 for d in differences)}/{len(matched)} evaluations")
    print(f"Median within-run gap (NoPE minus RoPE): {median(differences):.4f}")
    print(f"Last gap at step {matched[-1][0]}: {differences[-1]:.4f}")
    long_run = validation("logs/exp_default.jsonl")
    target = 1.45
    first = min(step for step, loss in long_run.items() if loss < target)
    last_above = max(step for step, loss in long_run.items() if loss >= target)
    tail = [step for step in sorted(long_run) if step > last_above]
    print(f"First below {target}: {long_run[first]:.4f} at {first:,}")
    if tail:
        print(f"Final {len(tail)} evaluations below target, beginning at step {tail[0]:,}")
    print(f"Last sampled validation at step {max(long_run)}: {long_run[max(long_run)]:.4f}")
