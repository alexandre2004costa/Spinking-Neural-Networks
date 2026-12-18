"""SNN vs ANN results chart, from the repo's results/*.csv (30 runs each).

Regenerate from the repo root (needs matplotlib):
    python docs/media/diagrams/results-chart.py . docs/media/diagrams/results-snn-vs-ann.png
"""
import csv, sys, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

repo, out = sys.argv[1], sys.argv[2]
ENVS = [("Cart", "CartPole"), ("CartCont", "CartPole\n(continuous)"),
        ("MountainCar", "MountainCar"), ("Pendulum", "Pendulum")]


def load(kind, env):
    path = os.path.join(repo, "results", f"results{kind}{env}30.csv")
    with open(path) as fh:
        rows = list(csv.reader(fh))
    head = rows[0]
    mi = head.index("mean")
    return {r[0]: float(r[mi]) for r in rows[1:] if r}


data = {k: [load(k, e) for e, _ in ENVS] for k in ("Ann", "Snn")}
panels = [
    ("Success rate (%)", lambda d: d["success"] * 100, "{:.0f}%", False),
    ("Generations used (mean)", lambda d: d["total_generations"], "{:.0f}", False),
    ("Time per decision (µs, log)", lambda d: d["mean_decision_time"] * 1e6, "{:.3g}", True),
]
COL = {"Ann": "#257de0", "Snn": "#f47230"}
NAME = {"Ann": "ANN (NEAT feed-forward)", "Snn": "SNN (Rate Izhikevich)"}
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.family": "Helvetica", "font.size": 11, "text.color": TXT,
                     "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2})
fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), dpi=110)
x = np.arange(len(ENVS))
w = 0.38
for ax, (title, fn, fmt, log) in zip(axes, panels):
    for j, kind in enumerate(("Ann", "Snn")):
        vals = [fn(d) for d in data[kind]]
        pos = x + (j - 0.5) * (w + 0.02)
        ax.bar(pos, vals, w, color=COL[kind], label=NAME[kind], zorder=2)
        for p, v in zip(pos, vals):
            ax.text(p, v * (1.15 if log else 1) + (0 if log else ax.get_ylim()[1] * 0 + 0.5),
                    fmt.format(v), ha="center", va="bottom", fontsize=9.5, color=TXT)
    if log:
        ax.set_yscale("log")
        ax.set_ylim(0.5, 2000)
        ax.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
        ax.minorticks_off()
    else:
        ax.set_ylim(0, max(fn(d) for k in data for d in data[k]) * 1.15)
    ax.set_title(title, loc="left", fontsize=12.5, fontweight="bold", color=TXT, pad=10)
    ax.set_xticks(x, [n for _, n in ENVS], fontsize=10)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)

h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper left", ncol=2, frameon=False, bbox_to_anchor=(0.012, 0.995), fontsize=11)
fig.text(0.012, 0.015, "Mean of 30 independent NEAT runs per configuration. Max generations: 100 (250 for continuous "
         "CartPole, where neither network reached the 5000-step target).", fontsize=9.5, color=TXT2)
fig.tight_layout(rect=(0, 0.04, 1, 0.92))
fig.savefig(out, facecolor="white")
print("wrote", out)
