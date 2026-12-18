"""Check the archived checkpoint experiments and recompute summaries without importing PyTorch."""

import json
import math
import re
from itertools import product
from pathlib import Path
from statistics import mean

DIR = Path(__file__).resolve().parents[1] / "docs" / "performance"


def read(name):
    return json.loads((DIR / f"{name}.json").read_text(encoding="utf-8"))


def check_resume(report):
    expected = set(product((11, 23, 42, 61, 83), (4, 8)))
    if (report["updates"], report["interval"], report["accumulation"], report["eval_interval"]) != (12, 4, 2, 3):
        raise ValueError("Unexpected replay protocol")
    for row in report["results"]:
        seed, start = row["seed"], row["next_step"]
        expected.remove((seed, start))
        n_eval = sum(i % 3 == 0 for i in range(start, 12))
        if (row["train_steps"], row["evaluations"], row["windows"]) != (12 - start, n_eval, 4 * (12 - start + n_eval)):
            raise ValueError("Replay trace has the wrong length")
        if row["exact_trace"] is not True or row["exact_final_checkpoint"] is not True:
            raise ValueError("Replay diverged")
    if expected:
        raise ValueError("Missing replay cases")


def cost(row):
    writes = sum(w["seconds"] for w in row["writes"])
    load = sum(r["reload_s"] for r in row["recoveries"])
    replay = sum(r["replay_s"] for r in row["recoveries"])
    return writes, load, replay


def check_trials(report):
    config = report["config"]
    total = config["total_steps"]
    intervals = report["intervals"]
    faults = report["faults"]
    if total != 1000 or intervals != [50, 100, 200, 500] or faults != [[153, 571], [334, 782], [467, 939]]:
        raise ValueError("Unexpected interval experiment")
    if report["smoke"] or report["tokens"] != 1284019:
        raise ValueError("Wrong input or smoke run")
    expected = {
        (b, i, f) for b, (early, late) in enumerate(faults, 1) for i in intervals for f in [(), (late,), (early, late)]
    }
    for row in report["results"]:
        i = row["interval"]
        expected.remove((row["block"], i, tuple(row["failures"])))
        if row["parameters"] != 2962048:
            raise ValueError("Unexpected model size")
        events = row["writes"]
        if [w["at"] for w in events] != list(range(i, total + 1, i)) or any(w["bytes"] <= 0 for w in events):
            raise ValueError("Unexpected save schedule")
        if [r["at"] for r in row["recoveries"]] != row["failures"]:
            raise ValueError("Missing recovery")
        for r in row["recoveries"]:
            if r["restart"] != r["at"] // i * i or r["repeated"] != r["at"] % i:
                raise ValueError("Recovery did not start at the most recent save")
        if row["updates"] != total + sum(t % i for t in row["failures"]):
            raise ValueError("Incorrect work total")
        durations = [w["seconds"] for w in events]
        for r in row["recoveries"]:
            durations.extend([r["reload_s"], r["replay_s"]])
        if not all(math.isfinite(t) and t > 0 for t in durations) or not sum(durations) < row["elapsed_s"] < math.inf:
            raise ValueError("Invalid timing breakdown")
    if expected:
        raise ValueError(f"{len(expected)} missing benchmark trials")
    rows = report["results"]
    for key in ["model_sha256", "optimizer_sha256", "trace_sha256"]:
        if len({r[key] for r in rows}) != 1 or not re.fullmatch("[a-f0-9]{64}", rows[0][key]):
            raise ValueError(f"Invalid or differing {key}")
    if len({r["final_step_loss"] for r in rows}) != 1 or not math.isfinite(rows[0]["final_step_loss"]):
        raise ValueError("Inconsistent terminal losses")


def grouped(report):
    return {
        (i, n): sorted(
            [r for r in report["results"] if r["interval"] == i and len(r["failures"]) == n], key=lambda r: r["block"]
        )
        for i in report["intervals"]
        for n in range(3)
    }


def check_legacy(report):
    modes = ("original", "next_index", "numpy_state", "both")
    expected = set(product((11, 23, 42, 61, 83), (3, 7), modes))
    for row in report["results"]:
        mode, step = row["mode"], row["checkpoint"]
        expected.remove((row["seed"], step, mode))
        advance = mode in ("next_index", "both")
        if row["updates"] != 13 - advance or row["resumed_at"] != step + advance:
            raise ValueError("Incorrect legacy update count")
        exact = mode == "both"
        if row["same_parameters"] != exact or row["same_loss_trace"] != exact:
            raise ValueError("Unexpected legacy replay result")
        delta = row["max_abs_delta"]
        if not math.isfinite(delta) or delta < 0 or (delta == 0) != exact:
            raise ValueError("Unexpected legacy parameter difference")
    if expected:
        raise ValueError("Missing legacy cases")


def main():
    check_legacy(read("legacy_replay"))
    print("Checked 40 legacy controls")
    for name in ("resume_cpu", "resume_cuda"):
        report = read(name)
        check_resume(report)
        print(f"{report['device']}  {len(report['results'])} exact continuations")
    report = read("checkpoint_intervals")
    check_trials(report)
    print("Mean seconds for 3 blocks. Repeated updates are shown in block order.")
    print("interval  faults   total     save   reload   replay   residual  repeated")
    for (interval, n), rows in grouped(report).items():
        elapsed = mean(r["elapsed_s"] for r in rows)
        write, load, replay = (mean(values) for values in zip(*map(cost, rows), strict=True))
        repeated = [r["updates"] - report["config"]["total_steps"] for r in rows]
        print(
            f"{interval:8d}  {n:6d}  {elapsed:6.2f}  {write:7.3f}  {load:7.3f}  {replay:7.3f}  "
            f"{elapsed - write - load - replay:8.3f}  {repeated}"
        )


if __name__ == "__main__":
    main()
