"""
demo_plot.py — live accuracy plot for demo video.

Run this in one terminal window, train_federated.py in another.
The plot updates automatically as each round completes.

Usage:
    python src/demo_plot.py --split iid
    python src/demo_plot.py --split non_iid
    python src/demo_plot.py --split non_iid_dropout
"""

import argparse
import json
import os
import time

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib import rcParams
from matplotlib.gridspec import GridSpec

# ── Style ─────────────────────────────────────────────────────────────────────
rcParams["font.family"] = "monospace"

BG      = "#0d0f14"
SURFACE = "#161920"
BORDER  = "#252830"
TEXT    = "#e8eaf0"
SUBTEXT = "#6b7280"
DIM     = "#2a2d35"

METHODS = {
    "centralized": {
        "path":  "outputs/metrics/centralized_metrics.json",
        "color": "#4f8ef7",
        "label": "Centralized",
    },
    "iid": {
        "path":  "outputs/metrics/federated_iid_metrics.json",
        "color": "#34d399",
        "label": "Federated IID",
    },
    "non_iid": {
        "path":  "outputs/metrics/federated_non_iid_metrics.json",
        "color": "#f59e42",
        "label": "Federated non-IID",
    },
    "non_iid_dropout": {
        "path":  "outputs/metrics/federated_non_iid_dropout_metrics.json",
        "color": "#f06292",
        "label": "Federated non-IID + Dropout",
    },
}

# order to draw (centralized always shown as reference)
DRAW_ORDER = ["centralized", "iid", "non_iid", "non_iid_dropout"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        choices=["iid", "non_iid", "non_iid_dropout"],
        default="iid",
        help="Which federated run to show live (centralized always shown)",
    )
    parser.add_argument("--interval", type=float, default=2.0,
                        help="Refresh interval in seconds")
    return parser.parse_args()


def load_accuracy(path, is_centralized=False):
    """Return (rounds, accuracies) or (None, None) if file missing/incomplete."""
    if not os.path.exists(path):
        return None, None
    try:
        with open(path) as f:
            data = json.load(f)
        if is_centralized:
            acc = data.get("test_accuracy", [])
            if not acc:
                return None, None
            return list(range(1, len(acc) + 1)), acc
        else:
            rm = data.get("round_metrics", [])
            if not rm:
                return None, None
            rounds = [r["round"] for r in rm]
            acc    = [r["test_accuracy"] for r in rm]
            return rounds, acc
    except (json.JSONDecodeError, KeyError):
        return None, None


def load_round_meta(path):
    """Return latest round info dict or None."""
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            data = json.load(f)
        rm = data.get("round_metrics", [])
        if rm:
            return rm[-1]
    except (json.JSONDecodeError, KeyError):
        pass
    return None


def make_figure():
    fig = plt.figure(figsize=(13, 6.5))
    fig.patch.set_facecolor(BG)
    gs = GridSpec(1, 1, figure=fig)
    ax = fig.add_subplot(gs[0, 0])
    ax.set_facecolor(SURFACE)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(which="both", length=0)
    ax.yaxis.grid(True, color=BORDER, linewidth=0.8, zorder=0)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)
    ax.set_xlabel("Round / Epoch", color=SUBTEXT, fontsize=9, labelpad=10)
    ax.set_ylabel("Test Accuracy", color=SUBTEXT, fontsize=9, labelpad=10)
    ax.tick_params(colors=SUBTEXT, labelsize=8.5)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    return fig, ax


def draw(ax, args, live_key):
    ax.cla()
    ax.set_facecolor(SURFACE)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(which="both", length=0, colors=SUBTEXT, labelsize=8.5)
    ax.yaxis.grid(True, color=BORDER, linewidth=0.8, zorder=0)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)
    ax.set_xlabel("Round / Epoch", color=SUBTEXT, fontsize=9, labelpad=10)
    ax.set_ylabel("Test Accuracy",  color=SUBTEXT, fontsize=9, labelpad=10)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    end_points = []

    keys_to_draw = ["centralized", live_key]

    for key in DRAW_ORDER:
        m = METHODS[key]
        is_cent = key == "centralized"
        rounds, acc = load_accuracy(m["path"], is_centralized=is_cent)

        if rounds is None:
            # draw a dimmed "waiting" label
            if key in keys_to_draw:
                ax.text(0.02, 0.5 if is_cent else 0.3,
                        f"⏳  waiting for {m['label']}...",
                        transform=ax.transAxes,
                        color=DIM, fontsize=9, va="center")
            continue

        alpha  = 1.0 if key in keys_to_draw else 0.25
        lw     = 2.2 if key in keys_to_draw else 1.2
        active = key in keys_to_draw

        ax.plot(rounds, acc,
                color=m["color"], linewidth=lw,
                alpha=alpha, zorder=3, label=m["label"])

        if active:
            ax.fill_between(rounds, acc,
                            alpha=0.07, color=m["color"], zorder=2)
            ax.scatter(rounds[-1], acc[-1],
                       color=m["color"], s=60, zorder=5, linewidths=0)
            end_points.append((rounds[-1], acc[-1], m["color"]))

    # ── end-of-line labels with collision avoidance ───────────────────────────
    if end_points:
        MIN_GAP = 0.032
        end_points.sort(key=lambda p: p[1])
        positions = [p[1] for p in end_points]
        for _ in range(10):
            for i in range(1, len(positions)):
                if positions[i] - positions[i - 1] < MIN_GAP:
                    mid = (positions[i] + positions[i - 1]) / 2
                    positions[i - 1] = mid - MIN_GAP / 2
                    positions[i]     = mid + MIN_GAP / 2

        x_max = max(p[0] for p in end_points)
        for (x_val, y_val, color), y_pos in zip(end_points, positions):
            ax.text(x_max + 0.25, y_pos,
                    f"{y_val:.4f}",
                    color=color, fontsize=8.5, va="center")

    # ── live round info badge ─────────────────────────────────────────────────
    meta = load_round_meta(METHODS[live_key]["path"])
    if meta:
        active_n  = len(meta.get("active_clients",  []))
        dropped_n = len(meta.get("dropped_clients", []))
        rnd       = meta.get("round", "?")
        badge = (f"  round {rnd}   "
                 f"active {active_n}   "
                 f"dropped {dropped_n}  ")
        ax.text(0.99, 0.02, badge,
                transform=ax.transAxes,
                color=SUBTEXT, fontsize=8, va="bottom", ha="right",
                bbox=dict(facecolor=BG, edgecolor=BORDER,
                          boxstyle="round,pad=0.4", linewidth=0.8))

    # ── legend ────────────────────────────────────────────────────────────────
    leg = ax.legend(loc="lower right",
                    frameon=True, framealpha=0.15,
                    edgecolor=BORDER, labelcolor=TEXT, fontsize=9)
    leg.get_frame().set_facecolor(SURFACE)


def main():
    args = parse_args()
    live_key = args.split

    fig, ax = make_figure()

    # titles
    live_label = METHODS[live_key]["label"]
    fig.text(0.03, 0.97, "ACCURACY PER ROUND",
             color=TEXT, fontsize=14, fontweight="bold", va="top")
    fig.text(0.03, 0.91, f"Fashion-MNIST  ·  live  ·  {live_label}",
             color=SUBTEXT, fontsize=9, va="top")

    plt.tight_layout(rect=[0, 0, 1, 1])
    fig.subplots_adjust(top=0.82)

    plt.ion()
    plt.show()

    print(f"👀  Watching metrics — refreshing every {args.interval}s")
    print(f"    Active run: {live_label}")
    print("    Press Ctrl+C to stop.\n")

    try:
        while True:
            draw(ax, args, live_key)
            fig.canvas.draw()
            fig.canvas.flush_events()
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n✓  Done.")
        plt.ioff()
        plt.show()


if __name__ == "__main__":
    main()