"""
make_demo_video.py — renders demo.mp4

Each method's accuracy curve draws in one by one,
then holds for a moment before the next appears.

Run:
    python src/make_demo_video.py
Output:
    demo.mp4
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib import rcParams

# ── Style ─────────────────────────────────────────────────────────────────────
rcParams["font.family"] = "monospace"

BG      = "#0d0f14"
SURFACE = "#161920"
BORDER  = "#252830"
TEXT    = "#e8eaf0"
SUBTEXT = "#6b7280"

METHODS = [
    ("Centralized",               "outputs/metrics/centralized_metrics.json",               "#4f8ef7"),
    ("Federated IID",             "outputs/metrics/federated_iid_metrics.json",             "#34d399"),
    ("Federated non-IID",         "outputs/metrics/federated_non_iid_metrics.json",         "#f59e42"),
    ("Federated non-IID+Dropout", "outputs/metrics/federated_non_iid_dropout_metrics.json", "#f06292"),
]

FPS          = 30
DRAW_FRAMES  = 60   # frames to draw each curve
HOLD_FRAMES  = 30   # frames to hold after each curve
END_HOLD     = 90   # frames to hold at the very end

# ── Load data ─────────────────────────────────────────────────────────────────
all_data = []
for label, path, color in METHODS:
    if not os.path.exists(path):
        print(f"⚠️  Missing: {path} — skipping")
        continue
    with open(path) as f:
        data = json.load(f)
    if "round_metrics" in data:
        xs = [r["round"]         for r in data["round_metrics"]]
        ys = [r["test_accuracy"] for r in data["round_metrics"]]
    elif "test_accuracy" in data and isinstance(data["test_accuracy"], list):
        ys = data["test_accuracy"]
        xs = list(range(1, len(ys) + 1))
    else:
        print(f"⚠️  Unknown structure: {path}")
        continue
    all_data.append((label, color, xs, ys))

if not all_data:
    raise RuntimeError("No metrics files found. Run training first.")

# ── Build frame timeline ──────────────────────────────────────────────────────
# Each method: DRAW_FRAMES frames to animate, then HOLD_FRAMES pause
# After all methods: END_HOLD frames
total_frames = len(all_data) * (DRAW_FRAMES + HOLD_FRAMES) + END_HOLD

# For each frame: which methods are visible and how far drawn (0.0–1.0)
def get_state(frame):
    """Returns list of (label, color, xs, ys, progress 0-1) for visible methods."""
    state = []
    for i, (label, color, xs, ys) in enumerate(all_data):
        start = i * (DRAW_FRAMES + HOLD_FRAMES)
        draw_end = start + DRAW_FRAMES
        hold_end = draw_end + HOLD_FRAMES
        if frame < start:
            break  # not yet
        elif frame < draw_end:
            progress = (frame - start) / DRAW_FRAMES
        else:
            progress = 1.0
        state.append((label, color, xs, ys, progress))
    return state

# ── Global x/y limits ────────────────────────────────────────────────────────
all_xs = [x for _, _, xs, _ in all_data for x in xs]
all_ys = [y for _, _, _, ys in all_data for y in ys]
x_min, x_max = min(all_xs), max(all_xs)
y_min = max(0.0, min(all_ys) - 0.05)
y_max = min(1.0, max(all_ys) + 0.06)

# ── Figure ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(13, 6.5))
fig.patch.set_facecolor(BG)
ax.set_facecolor(SURFACE)

for spine in ax.spines.values():
    spine.set_visible(False)
ax.tick_params(which="both", length=0, colors=SUBTEXT, labelsize=8.5)
ax.yaxis.grid(True, color=BORDER, linewidth=0.8, zorder=0)
ax.xaxis.grid(False)
ax.set_axisbelow(True)
ax.set_xlim(x_min - 0.3, x_max + 1.2)
ax.set_ylim(y_min, y_max)
ax.set_xlabel("Round / Epoch", color=SUBTEXT, fontsize=9, labelpad=10)
ax.set_ylabel("Test Accuracy",  color=SUBTEXT, fontsize=9, labelpad=10)
ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

plt.tight_layout(rect=[0, 0, 1, 1])
fig.subplots_adjust(top=0.82)

title_txt = fig.text(0.03, 0.97, "ACCURACY PER ROUND",
                     color=TEXT, fontsize=14, fontweight="bold", va="top")
fig.text(0.03, 0.91, "Fashion-MNIST  ·  all methods",
         color=SUBTEXT, fontsize=9, va="top")

# ── Animation update ──────────────────────────────────────────────────────────
def update(frame):
    ax.cla()
    ax.set_facecolor(SURFACE)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(which="both", length=0, colors=SUBTEXT, labelsize=8.5)
    ax.yaxis.grid(True, color=BORDER, linewidth=0.8, zorder=0)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)
    ax.set_xlim(x_min - 0.3, x_max + 1.2)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("Round / Epoch", color=SUBTEXT, fontsize=9, labelpad=10)
    ax.set_ylabel("Test Accuracy",  color=SUBTEXT, fontsize=9, labelpad=10)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    state = get_state(frame)
    end_points = []

    for label, color, xs, ys, progress in state:
        # interpolate how much of the line to show
        n_total = len(xs)
        n_show  = max(1, int(np.ceil(progress * n_total)))
        # smooth last segment
        if n_show < n_total:
            frac = (progress * n_total) - (n_show - 1)
            x_last = xs[n_show - 2] + frac * (xs[n_show - 1] - xs[n_show - 2])
            y_last = ys[n_show - 2] + frac * (ys[n_show - 1] - ys[n_show - 2])
            draw_xs = list(xs[:n_show - 1]) + [x_last]
            draw_ys = list(ys[:n_show - 1]) + [y_last]
        else:
            draw_xs = xs
            draw_ys = ys

        ax.plot(draw_xs, draw_ys,
                color=color, linewidth=2.4, zorder=3, label=label)
        ax.fill_between(draw_xs, draw_ys,
                        alpha=0.08, color=color, zorder=2)

        # dot at tip
        ax.scatter(draw_xs[-1], draw_ys[-1],
                   color=color, s=60, zorder=5, linewidths=0)

        # show final value label only when fully drawn
        if progress >= 1.0:
            end_points.append((xs[-1], ys[-1], color))

    # collision-safe end labels
    if end_points:
        MIN_GAP = 0.03
        end_points.sort(key=lambda p: p[1])
        positions = [p[1] for p in end_points]
        for _ in range(10):
            for i in range(1, len(positions)):
                if positions[i] - positions[i - 1] < MIN_GAP:
                    mid = (positions[i] + positions[i - 1]) / 2
                    positions[i - 1] = mid - MIN_GAP / 2
                    positions[i]     = mid + MIN_GAP / 2
        for (x_val, y_val, color), y_pos in zip(end_points, positions):
            ax.text(x_max + 0.35, y_pos,
                    f"{y_val:.4f}",
                    color=color, fontsize=8.5, va="center")

    # legend
    if state:
        leg = ax.legend(loc="lower right",
                        frameon=True, framealpha=0.15,
                        edgecolor=BORDER, labelcolor=TEXT, fontsize=9)
        leg.get_frame().set_facecolor(SURFACE)

    # round counter badge
    completed = sum(1 for *_, p in state if p >= 1.0)
    if completed < len(all_data):
        current = state[-1] if state else None
        if current and current[-1] < 1.0:
            _, _, xs, ys, progress = current
            n = max(1, int(np.ceil(progress * len(xs))))
            badge = f"  round {n} / {len(xs)}  "
            ax.text(0.99, 0.02, badge,
                    transform=ax.transAxes,
                    color=SUBTEXT, fontsize=8, va="bottom", ha="right",
                    bbox=dict(facecolor=BG, edgecolor=BORDER,
                              boxstyle="round,pad=0.4", linewidth=0.8))

ani = FuncAnimation(fig, update, frames=total_frames, interval=1000 / FPS)

# ── Save ──────────────────────────────────────────────────────────────────────
out = "demo.mp4"
writer = FFMpegWriter(fps=FPS, bitrate=3000,
                      metadata={"title": "Federated Learning Demo"})

print(f"Rendering {total_frames} frames at {FPS}fps → {out}")
ani.save(out, writer=writer, dpi=140,
         savefig_kwargs={"facecolor": BG})
print(f"✓  Saved → {out}")