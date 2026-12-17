"""Print logged metrics for each run, including restarts in appended JSONL files."""

import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def runs(path):
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if rows and (row["step"] < rows[-1]["step"] or row["elapsed_total"] < rows[-1]["elapsed_total"]):
                yield rows
                rows = []
            rows.append(row)
    if rows:
        yield rows


def summarize(path, rows):
    evaluation = [r for r in rows if r["split"] == "eval"]
    train = [r for r in rows if r["split"] == "train"]
    rates = [r["tokens_per_sec"] for r in train if r["step"] > 0]
    if not train or not rates:
        raise ValueError(f"No usable training samples in {path}")
    if any(not math.isclose(math.exp(r["val_loss"]), r["val_ppl"], rel_tol=1e-5) for r in evaluation):
        raise ValueError(f"Inconsistent loss and perplexity in {path}")
    if evaluation:
        final = evaluation[-1]
        measured = f'{final["step"]} | {final["val_loss"]:.4f} | {final["val_ppl"]:.2f}'
    else:
        measured = "— | — | —"
    return f'| {path.relative_to(ROOT).as_posix()} | {train[-1]["step"]} | {measured} | {median(rates):,.0f} |'


if __name__ == "__main__":
    print("| File | Last train step | Eval step | Loss | PPL | Median logged tokens/s |")
    print("|:---|---:|---:|---:|---:|---:|")
    for path in sorted((ROOT / "data").rglob("*.jsonl")):
        for rows in runs(path):
            print(summarize(path, rows))
