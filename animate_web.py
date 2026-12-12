import matplotlib
matplotlib.use("Agg")  # Headless backend so GIF export works locally and in Codespaces

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection

from spider_optimizer import SpiderWebOptimizer


def rastrigin(x):
    """2D Rastrigin function: global minimum f(0, 0) = 0."""
    A = 10.0
    return A * len(x) + np.sum(x**2 - A * np.cos(2 * np.pi * x))


def run_and_animate(save_gif=True, gif_path="spider_web_opt.gif"):
    bounds = [(-5.12, 5.12), (-5.12, 5.12)]

    opt = SpiderWebOptimizer(
        func=rastrigin,
        bounds=bounds,
        n_spiders=45,
        max_iter=80,
        gamma=5.0,
        inertia=0.45,
        attraction=1.1,
        scout_ratio=0.2,
        noise_scale=0.04,
        seed=42,
    )
    best_pos, best_score, history = opt.optimize(record_history=True)
    print(f"Best Position: {np.round(best_pos, 5)} | Best Score: {best_score:.6f}")

    # Build background contour grid
    x_grid = np.linspace(bounds[0][0], bounds[0][1], 200)
    y_grid = np.linspace(bounds[1][0], bounds[1][1], 200)
    X, Y = np.meshgrid(x_grid, y_grid)
    Z = 20.0 + (X**2 - 10 * np.cos(2 * np.pi * X)) + (Y**2 - 10 * np.cos(2 * np.pi * Y))

    # Set up dark-mode figure
    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1.3, 1]}
    )
    fig.patch.set_facecolor("#0d1117")
    ax1.set_facecolor("#0d1117")
    ax2.set_facecolor("#0d1117")

    # Left panel: 2D web search space
    ax1.contourf(X, Y, Z, levels=35, cmap="magma", alpha=0.85)
    ax1.scatter(
        [0], [0], color="#00ff88", marker="x", s=100, lw=2,
        label="True Optimum (0,0)", zorder=5,
    )

    silk_lines = LineCollection([], colors="#58a6ff", linewidths=0.7, alpha=0.35, zorder=3)
    ax1.add_collection(silk_lines)

    hunters_scatter = ax1.scatter(
        [], [], c="#ffffff", edgecolors="#00d4ff", s=45, label="Hunters", zorder=4
    )
    scouts_scatter = ax1.scatter(
        [], [], c="#ff9f1c", marker="^", s=55, label="Scouts", zorder=4
    )
    best_scatter = ax1.scatter(
        [], [], c="#ff3366", marker="*", s=180, edgecolors="white", lw=0.8,
        label="Alpha Spider", zorder=6,
    )

    ax1.set_xlim(bounds[0])
    ax1.set_ylim(bounds[1])
    ax1.set_title("Spider Web Vibration Optimizer (2D Rastrigin)", fontsize=11, pad=10)
    ax1.set_xlabel("x1")
    ax1.set_ylabel("x2")
    ax1.legend(loc="upper right", fontsize=8, framealpha=0.6)

    # Right panel: Convergence curve
    best_scores = history["best_score"]
    (conv_line,) = ax2.plot([], [], color="#00d4ff", lw=2)
    ax2.set_xlim(0, len(best_scores))
    ax2.set_ylim(0, max(best_scores) * 1.05 + 1e-3)
    ax2.set_title("Convergence Curve", fontsize=11, pad=10)
    ax2.set_xlabel("Iteration")
    ax2.set_ylabel("Best f(x)")
    ax2.grid(color="#30363d", linestyle="--", linewidth=0.6)
    status_text = ax2.text(
        0.55, 0.85, "", transform=ax2.transAxes, fontsize=9,
        bbox=dict(facecolor="#161b22", edgecolor="#30363d", boxstyle="round,pad=0.4"),
    )

    def update(frame):
        pos = history["positions"][frame]
        targets = history["targets"][frame]
        scouts = history["scout_mask"][frame]
        hunters = ~scouts
        b_pos = history["best_pos"][frame]
        b_score = history["best_score"][frame]

        segments = [
            [pos[i], pos[targets[i]]]
            for i in range(len(pos))
            if hunters[i] and targets[i] != i
        ]
        silk_lines.set_segments(segments)

        hunters_scatter.set_offsets(pos[hunters])
        scouts_scatter.set_offsets(pos[scouts])
        best_scatter.set_offsets([b_pos])

        conv_line.set_data(range(frame + 1), best_scores[: frame + 1])
        status_text.set_text(
            f"Iter: {frame + 1}/{len(best_scores)}\nBest f(x): {b_score:.5f}"
        )
        return (
            silk_lines,
            hunters_scatter,
            scouts_scatter,
            best_scatter,
            conv_line,
            status_text,
        )

    anim = FuncAnimation(fig, update, frames=len(best_scores), interval=100, blit=False)
    plt.tight_layout()

    if save_gif:
        print(f"Saving animation to {gif_path}...")
        anim.save(gif_path, writer="pillow", fps=12)
        print("Done!")
    plt.close(fig)


if __name__ == "__main__":
    run_and_animate(save_gif=True)