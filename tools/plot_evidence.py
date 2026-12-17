"""Rebuild the two README figures from the archived logs and GPU profiles."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from compare_runs import ROOT, matched_losses, profiles, validation

INK = "#152d45"
GREY = "#435d71"
TEAL = "#00766f"
BLUE = "#3653be"
GOLD = "#b54713"


def panels(heading, subtitle, titles):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    fig.subplots_adjust(left=0.077, right=0.964, bottom=0.166, top=0.685, wspace=0.29)
    fig.text(0.038, 0.895, heading, weight="bold", color=INK, fontsize=18)
    fig.text(0.038, 0.811, subtitle, fontsize=11.5, color=GREY)
    for ax, title in zip(axes, titles):
        ax.set_title(title, loc="left", pad=10, weight="bold", fontsize=12, color=INK)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dde6ec", linewidth=0.9)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6, labelsize=10.5, colors=GREY)
    return fig, axes


def save(fig, name):
    directory = ROOT / "docs" / "figures"
    directory.mkdir(exist_ok=True)
    fig.savefig(directory / f"{name}.png", dpi=140, facecolor="white")
    plt.close(fig)


def gpu(fixed=False):
    reports = profiles(("fixed_up", "fixed_down")) if fixed else profiles()
    fig, axes = panels(
        "The same 4,096 tokens per update, three ways" if fixed else "Varying the batch size",
        "RTX 4060 Laptop GPU   /   FP32   /   256 tokens per sequence   /   30 timed updates per setting",
        ["Training throughput  ·  tokens/s", "Peak tensor allocation  ·  MiB"],
    )
    batches = sorted(reports[0]["options"]["batches"])
    x = list(range(len(batches)))
    for report, color, shift, label in zip(reports, [TEAL, BLUE], [-0.17, 0.17], ["Ascending", "Descending"]):
        rows = sorted(report["results"], key=lambda r: r["batch"])
        for ax, field, scale in zip(axes, ["tokens_per_second", "peak_allocated_bytes"], [1, 2**20]):
            ax.bar([v + shift for v in x], [r[field] / scale for r in rows], width=0.31,
                   label=label, color=color)
    for ax, step in zip(axes, [5000, 500]):
        ax.set_xticks(x, labels=[f"{b} × {16 // b}" for b in batches] if fixed else batches)
        ax.set_xlabel("Microbatch × accumulation steps" if fixed else "Sequences per update",
                      color=GREY, labelpad=6, fontsize=11)
        top = 6 if step == 5000 else 5
        ax.set_yticks([n * step for n in range(top + 1)], labels=[f"{n * step:,}" for n in range(top + 1)])
        ax.set_ylim(0, (top + 0.25) * step)
    axes[1].legend(frameon=False, loc="upper left", fontsize=10, labelcolor=INK, title="Microbatch order",
                   title_fontsize=10, borderpad=0, handlelength=1.2)
    save(fig, "accumulation" if fixed else "gpu")


def quality():
    long_run = validation("logs/exp_default.jsonl")
    comparisons = matched_losses()
    fig, (left, right) = panels(
        "TinyStories validation loss",
        "Separate training schedules   /   sampled windows   /   each point is one logged evaluation",
        ["80,000-step schedule  ·  cross-entropy", "5,000-step runs  ·  NoPE loss − RoPE loss"],
    )
    left.plot(list(long_run), list(long_run.values()), ".-", color=TEAL, lw=1.6, ms=4.6)
    left.set_xticks([0, 20000, 40000, 60000, 80000], labels=["0", "20k", "40k", "60k", "80k"])
    left.set_yticks([1.4, 1.8, 2.2, 2.6, 3.0])
    left.set_ylim(1.27, 3.12)
    last = max(long_run)
    left.scatter(last, long_run[last], s=40, color=TEAL, zorder=3)
    left.annotate(f"{long_run[last]:.4f} at {last // 1000}k", (last, long_run[last]),
                  xytext=(40500, 1.90), color=TEAL, weight="bold", fontsize=11,
                  arrowprops={"arrowstyle": "-", "color": TEAL})
    steps, gaps = zip(*[(step, b - a) for step, a, b in comparisons])
    right.plot(steps, gaps, "o-", lw=1.8, color=GOLD, ms=4.1)
    right.set_xticks([0, 1000, 2000, 3000, 4000, 5000], labels=["0", "1k", "2k", "3k", "4k", "5k"])
    right.set_xlim(0, 5000)
    right.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    right.set_ylim(-0.014, 0.435)
    right.axhline(0, color=GREY, lw=1)
    right.text(0.48, 0.78, "Positive gap favors RoPE", color=GOLD,
               fontsize=10.5, transform=right.transAxes, weight="bold")
    for ax in (left, right):
        ax.set_xlabel("Training step", color=GREY, labelpad=6, fontsize=11)
    save(fig, "validation")


if __name__ == "__main__":
    gpu(fixed=True)
    gpu()
    quality()
