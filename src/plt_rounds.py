import json
import os
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib import rcParams

# ── Style ────────────────────────────────────────────────────────────────────
rcParams["font.family"] = "monospace"

BG      = "#0d0f14"
SURFACE = "#161920"
BORDER  = "#252830"
TEXT    = "#e8eaf0"
SUBTEXT = "#6b7280"

METHODS = {
    "Centralized":              ("outputs/metrics/centralized_metrics.json",              "#4f8ef7"),
    "Federated IID":            ("outputs/metrics/federated_iid_metrics.json",            "#34d399"),
    "Federated non-IID":        ("outputs/metrics/federated_non_iid_metrics.json",        "#f59e42"),
    "Federated non-IID+Dropout":("outputs/metrics/federated_non_iid_dropout_metrics.json","#f06292"),
}
RESULTS_DIR = "results"

# ── Figure ───────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 5.5))
fig.patch.set_facecolor(BG)
ax.set_facecolor(SURFACE)

for spine in ax.spines.values():
    spine.set_visible(False)
ax.tick_params(which="both", length=0)
ax.yaxis.grid(True, color=BORDER, linewidth=0.8, zorder=0)
ax.xaxis.grid(False)
ax.set_axisbelow(True)

# ── Plot each method ─────────────────────────────────────────────────────────
end_points = []
for label, (path, color) in METHODS.items():
    if not os.path.exists(path):
        print(f"⚠️  Missing: {path}")
        continue

    with open(path) as f:
        data = json.load(f)

    if "round_metrics" in data:
        rounds = [r["round"]         for r in data["round_metrics"]]
        acc    = [r["test_accuracy"] for r in data["round_metrics"]]
    elif "test_accuracy" in data and isinstance(data["test_accuracy"], list):
        acc    = data["test_accuracy"]
        rounds = list(range(1, len(acc) + 1))
    else:
        print(f"⚠️  Unknown structure: {path}")
        continue

    # main line
    ax.plot(rounds, acc,
            color=color, linewidth=2.2, zorder=3, label=label)

    # subtle fill under line
    ax.fill_between(rounds, acc,
                    alpha=0.07, color=color, zorder=2)

    # dot at final point
    ax.scatter(rounds[-1], acc[-1],
               color=color, s=55, zorder=5, linewidths=0)

    # store for later label placement
    end_points.append((rounds[-1], acc[-1], color, label))

# ── End-of-line labels with collision avoidance ──────────────────────────────
MIN_GAP = 0.032   # зазор в единицах оси Y

end_points.sort(key=lambda p: p[1])  # снизу вверх

positions = [p[1] for p in end_points]

# несколько проходов чтобы разтолкать все метки
for _ in range(10):
    for i in range(1, len(positions)):
        if positions[i] - positions[i-1] < MIN_GAP:
            mid = (positions[i] + positions[i-1]) / 2
            positions[i-1] = mid - MIN_GAP / 2
            positions[i]   = mid + MIN_GAP / 2

for (x_val, y_val, color, _lbl), y_pos in zip(end_points, positions):
    ax.text(x_val + 0.3, y_pos,
            f"{y_val:.4f}",
            color=color, fontsize=8.5, va="center")

# ── Axes ─────────────────────────────────────────────────────────────────────
ax.set_xlabel("Round", color=SUBTEXT, fontsize=9, labelpad=10)
ax.set_ylabel("Test Accuracy", color=SUBTEXT, fontsize=9, labelpad=10)
ax.tick_params(colors=SUBTEXT, labelsize=8.5)
ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

# ── Legend ───────────────────────────────────────────────────────────────────
leg = ax.legend(
    loc="lower right",
    frameon=True,
    framealpha=0.15,
    edgecolor=BORDER,
    labelcolor=TEXT,
    fontsize=9,
)
leg.get_frame().set_facecolor(SURFACE)

# ── Titles ───────────────────────────────────────────────────────────────────
plt.tight_layout(rect=[0, 0, 1, 1])
fig.subplots_adjust(top=0.82)

fig.text(0.03, 0.97, "ACCURACY PER ROUND",
         color=TEXT, fontsize=14, fontweight="bold", va="top")
fig.text(0.03, 0.91, "Fashion-MNIST  ·  all methods",
         color=SUBTEXT, fontsize=9, va="top")
os.makedirs(RESULTS_DIR, exist_ok=True)
plt.savefig(
    os.path.join(RESULTS_DIR, "iid_accuracy_rounds.png"),
    dpi=160,
    bbox_inches="tight",
    facecolor=BG
)
print("✓  Saved → results/iid_accuracy_rounds.png")
