import json
import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
import numpy as np
from matplotlib import rcParams

rcParams["font.family"] = "monospace"
rcParams["axes.unicode_minus"] = False

METRICS_DIR = "outputs/metrics"
RESULTS_DIR = "results"

files = {
    "Centralized":                   "centralized_metrics.json",
    "Federated IID":                 "federated_iid_metrics.json",
    "Federated non-IID":             "federated_non_iid_metrics.json",
    "Federated non-IID\n+ Dropout":  "federated_non_iid_dropout_metrics.json",
}


BG        = "#0d0f14"
SURFACE   = "#161920"
BORDER    = "#252830"
TEXT      = "#e8eaf0"
SUBTEXT   = "#6b7280"
ACCENT    = "#f0f0f0"

COLORS = [
    "#4f8ef7",   # blue   — Centralized
    "#34d399",   # green  — IID
    "#f59e42",   # orange — non-IID
    "#f06292",   # pink   — dropout
]


results = []
for name, filename in files.items():
    path = os.path.join(METRICS_DIR, filename)
    if not os.path.exists(path):
        print(f"⚠️  Missing: {filename}")
        results.append({"Method": name, "Accuracy": None, "Loss": None})
        continue
    with open(path) as f:
        data = json.load(f)
    results.append({
        "Method":   name,
        "Accuracy": data.get("final_test_accuracy"),
        "Loss":     data.get("final_test_loss"),
    })

df = pd.DataFrame(results)
print("\n=== Results Table ===")
print(df.to_string(index=False))
os.makedirs(RESULTS_DIR, exist_ok=True)
df.to_csv(os.path.join(RESULTS_DIR, "comparison_results.csv"), index=False)

labels   = [m.replace("\n", " ") for m in df["Method"]]
x        = np.arange(len(labels))

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.patch.set_facecolor(BG)

def style_ax(ax, title, ylabel, values, unit="", y_min=None, y_max=None):
    ax.set_facecolor(SURFACE)


    ax.yaxis.grid(True, color=BORDER, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.xaxis.grid(False)


    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis="both", which="both", length=0)


    valid = [v for v in values if v is not None]
    if valid:
        lo = (y_min if y_min is not None else min(valid) * 0.93)
        hi = (y_max if y_max is not None else max(valid) * 1.07)
        ax.set_ylim(lo, hi)

    bar_width = 0.52
    bars = ax.bar(x, values, width=bar_width, color=COLORS,
                  zorder=3, linewidth=0)


    for bar, color in zip(bars, COLORS):
        h = bar.get_height()
        bx = bar.get_x()
        bw = bar.get_width()
        ax.plot([bx, bx + bw], [h, h], color=color,
                linewidth=1.6, solid_capstyle="round", zorder=4)


    for bar, val in zip(bars, values):
        if val is None:
            continue
        label = f"{val:.4f}{unit}" if abs(val) < 10 else f"{val:.2f}{unit}"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (hi - lo) * 0.015,
            label,
            ha="center", va="bottom",
            color=ACCENT, fontsize=9, fontweight="bold",
        )


    short_labels = [m.replace("\n", "\n") for m in df["Method"]]
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, color=TEXT, fontsize=9.5,
                       linespacing=1.4)
    ax.tick_params(axis="x", pad=8)

  
    ax.tick_params(axis="y", colors=SUBTEXT, labelsize=8.5)


    ax.set_ylabel(ylabel, color=SUBTEXT, fontsize=9, labelpad=10)
    ax.set_title(title, color=TEXT, fontsize=13, fontweight="bold",
                 pad=18, loc="left")

acc_vals  = df["Accuracy"].tolist()
loss_vals = df["Loss"].tolist()

style_ax(axes[0], "Test Accuracy", "Accuracy", acc_vals, unit="",
         y_min=None)  
style_ax(axes[1], "Test Loss",     "Loss",     loss_vals, unit="")


valid_loss = [v for v in loss_vals if v is not None]
if valid_loss and max(valid_loss) / (min(valid_loss) + 1e-9) > 5:
    axes[1].set_yscale("log")
    axes[1].yaxis.set_major_formatter(
        plt.FuncFormatter(lambda v, _: f"{v:.3g}")
    )
    axes[1].set_title("Test Loss  (log scale)", color=TEXT,
                      fontsize=13, fontweight="bold", pad=18, loc="left")


patches = [
    mpatches.Patch(color=COLORS[i], label=labels[i])
    for i in range(len(labels))
]
fig.legend(
    handles=patches,
    loc="lower center",
    ncol=4,
    frameon=False,
    fontsize=9,
    labelcolor=TEXT,
    bbox_to_anchor=(0.5, -0.04),
    handlelength=1.2,
    handleheight=0.9,
)


fig.suptitle(
    "FEDERATED LEARNING  ·  COMPARISON",
    color=TEXT, fontsize=15, fontweight="bold",
    y=1.02, x=0.07, ha="left",
)
fig.text(0.07, 0.97, "Fashion-MNIST  ·  final round metrics",
         color=SUBTEXT, fontsize=9)

plt.tight_layout(rect=[0, 0.06, 1, 1])
plt.savefig(
    os.path.join(RESULTS_DIR, "accuracy_comparison.png"),
    dpi=160,
    bbox_inches="tight",
    facecolor=BG
)
plt.show()
print("✓  Saved → results/accuracy_comparison.png")
