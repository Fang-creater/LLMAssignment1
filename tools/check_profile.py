"""Recompute the benchmark summary from recorded samples using only the standard library."""

import json
import math
from pathlib import Path
from statistics import median


def check(report):
    opts = report["options"]
    rows = report["results"]
    if [row["batch"] for row in rows] != opts["batches"]:
        raise ValueError("Batch order does not match command")
    for row in rows:
        for field in ("step_ms", "load_ms"):
            samples = row[field]
            if len(samples) != opts["steps"] or not all(t > 0 and math.isfinite(t) for t in samples):
                raise ValueError(f"Invalid {field} samples")
            if abs(median(samples) - row[f"median_{field}"]) > 0.00051:
                raise ValueError(f"Inconsistent {field} median")
        tokens = row["batch"] * report["config"]["context_length"] * opts["steps"]
        throughput = tokens * 1000 / sum(row["step_ms"])
        if abs(throughput - row["tokens_per_second"]) > 0.51:
            raise ValueError("Inconsistent throughput")
        print(f'{row["batch"]:>2} sequences   {throughput:>7,.0f} tokens/s   '
              f'{row["peak_allocated_bytes"] / 2**20:>6,.0f} MiB allocated')


if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[1] / "docs" / "performance"
    for name in ("ascending.json", "descending.json"):
        print(name)
        check(json.loads((folder / name).read_text(encoding="utf-8")))
