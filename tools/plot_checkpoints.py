"""Render the checkpoint study from the archived JSON. Only Matplotlib is required."""

from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from check_recovery import check_trials, cost, grouped, read

INK = "#152d45"
GREY = "#465e70"
TEAL = "#00766f"
BLUE = "#3653be"
GOLD = "#b54713"
GRID = "#dce5ed"
OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"


def panels(title, note, titles):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.3))
    fig.subplots_adjust(left=0.07, right=0.96, bottom=0.19, top=0.626, wspace=0.26)
    fig.text(0.033, 0.899, title, color=INK, weight="bold", fontsize=19)
    fig.text(0.033, 0.822, note, color=GREY, fontsize=11.5)
    for ax, heading in zip(axes, titles, strict=True):
        ax.set_title(heading, loc="left", color=INK, fontsize=13, weight="bold", pad=34)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", linewidth=0.9, color=GRID)
        ax.set_axisbelow(True)
        ax.tick_params(colors=GREY, length=0, pad=7, labelsize=10.5)
    return fig, axes


def legend(ax, **kwargs):
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.01, 1.01),
        ncol=3,
        frameon=False,
        handlelength=1.6,
        handletextpad=0.5,
        columnspacing=1.2,
        labelcolor=GREY,
        borderaxespad=0,
        fontsize=10.5,
        **kwargs,
    )


def timing(report):
    groups = grouped(report)
    intervals = report["intervals"]
    fig, (a, b) = panels(
        "Checkpoint frequency and time to complete 1,000 updates",
        "TinyStories sample   /   2.96M parameters   /   FP32   /   RTX 4060 Laptop GPU   /   Three matched blocks",
        ["A    First update to final save (s)", "B    Time by operation with two rollbacks (s)"],
    )
    for ax in [a, b]:
        ax.set_xticks(range(4), intervals)
        ax.set_xlabel("Updates between checkpoints", color=GREY, fontsize=11, labelpad=9)
        ax.set_xlim(-0.47, 3.47)
    for n, (title, color, marker) in enumerate([("No rollback", TEAL, "o"), ("One", BLUE, "s"), ("Two", GOLD, "D")]):
        points = [[r["elapsed_s"] for r in groups[i, n]] for i in intervals]
        a.plot(range(4), list(map(mean, points)), marker=marker, color=color, ms=6.8, lw=2.0, label=title)
        for k, runs in enumerate(points):
            a.scatter(
                [k + 0.085 * (n - 1)] * 3,
                runs,
                facecolor=color,
                s=23,
                alpha=0.39,
                marker=marker,
                edgecolor="white",
                linewidth=0.35,
                zorder=3,
            )
    lo = min(r["elapsed_s"] for r in report["results"])
    hi = max(r["elapsed_s"] for r in report["results"])
    a.set_ylim(int(lo) - 1, hi + 1)
    legend(a)
    bottoms = [0.0] * 4
    for part, (name, color) in enumerate([("Write", TEAL), ("Reload", BLUE), ("Recompute", GOLD)]):
        times = [mean(cost(r)[part] for r in groups[i, 2]) for i in intervals]
        b.bar(range(4), times, width=0.54, bottom=bottoms, color=color, label=name)
        bottoms = [t + s for t, s in zip(times, bottoms, strict=True)]
    for x, seconds in enumerate(bottoms):
        b.text(x, seconds + max(bottoms) * 0.033, f"{seconds:.2f}", ha="center", color=INK, fontsize=11, weight="bold")
    b.set_ylim(0, max(bottoms) * 1.22)
    legend(b)
    fig.text(
        0.035,
        0.036,
        "Lines and bars show means. Faint marks show individual runs. "
        "Recovery rebuilds training state inside a running process.",
        color=GREY,
        fontsize=10.5,
    )
    fig.savefig(OUT / "checkpoint_cost.png", dpi=155, facecolor="white")
    plt.close(fig)


def timeline(report):
    groups = grouped(report)
    fig, (a, b) = panels(
        "How failure timing changes the cost of replay",
        "Two interruptions after 334 and 782 completed updates   /   Each row uses the same model, input stream and schedule",
        ["A    Work repeated during recovery", "B    Repeat counts by interruption"],
    )
    fig.subplots_adjust(wspace=0.38, left=0.092, right=0.94)
    intervals = report["intervals"]
    for ax in (a, b):
        ax.set_yticks(range(4), [f"Every {n}" for n in intervals])
        ax.set_ylim(3.6, -0.6)
        ax.grid(False)
    a.set_xlim(-10, 1010)
    a.set_xticks([0, 250, 500, 750, 1000])
    a.set_xlabel("Completed updates", color=GREY, fontsize=11, labelpad=8)
    for k, t in enumerate(report["faults"][1]):
        a.axvline(t, color=[BLUE, GOLD][k], lw=1.2, ls=(0, (3, 3)))
        a.text(t, -0.87, f"Step {t}", color=[BLUE, GOLD][k], ha="center", weight="bold", fontsize=11)
    for y, interval in enumerate(intervals):
        row = groups[interval, 2][1]
        a.barh(y, 1000, height=0.30, color="#dee7ed")
        stops = [0] + [w["at"] for w in row["writes"]]
        a.vlines(stops, y - 0.235, y + 0.235, color=TEAL, linewidth=1.6)
        stack = 0
        for event, color in zip(row["recoveries"], [BLUE, GOLD], strict=True):
            length = event["repeated"]
            a.barh(y, length, left=event["restart"], height=0.30, color=color, zorder=3)
            b.barh(y, length, left=stack, height=0.46, color=color)
            if length >= 82:
                b.text(stack + length / 2, y, str(length), ha="center", va="center", color="white", fontsize=10.5)
            stack += length
        b.text(stack + 14, y, f"{stack} steps", va="center", color=INK, fontsize=11, weight="bold")
    b.set_xlim(0, 780)
    b.set_xticks([0, 200, 400, 600])
    b.set_xlabel("Repeated optimizer updates", color=GREY, fontsize=11, labelpad=8)
    b.grid(axis="x", color=GRID)
    legend(b, handles=[Patch(color=BLUE, label="First interruption"), Patch(color=GOLD, label="Second")])
    fig.text(
        0.035,
        0.036,
        "Green marks show available states, including initialization at step 0. "
        "Coloured segments run from the last saved state to each interruption.",
        color=GREY,
        fontsize=10.5,
    )
    fig.savefig(OUT / "checkpoint_replay.png", dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    report = read("checkpoint_intervals")
    check_trials(report)
    OUT.mkdir(exist_ok=True, parents=True)
    timing(report)
    timeline(report)
