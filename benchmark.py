import inspect
import time
import matplotlib
matplotlib.use("Agg")

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution

from spider_optimizer import SpiderWebOptimizer


# ---------------------------------------------------------------------
# 1. Benchmark Functions (all have global minimum f(x*) = 0.0)
# ---------------------------------------------------------------------
def rastrigin(x):
    """Multimodal landscape with regular local minima. Optimum: (0, ..., 0)."""
    A = 10.0
    return float(A * len(x) + np.sum(x**2 - A * np.cos(2.0 * np.pi * x)))


def ackley(x):
    """Flat outer plateau with a deep central funnel. Optimum: (0, ..., 0)."""
    a, b, c = 20.0, 0.2, 2.0 * np.pi
    d = len(x)
    term1 = -a * np.exp(-b * np.sqrt(np.sum(x**2) / d))
    term2 = -np.exp(np.sum(np.cos(c * x)) / d)
    return float(term1 + term2 + a + np.e)


def rosenbrock(x):
    """Narrow, curved parabolic valley. Optimum: (1, ..., 1)."""
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))


# ---------------------------------------------------------------------
# 2. Fair Function-Evaluation Tracker
# ---------------------------------------------------------------------
class EvalTracker:
    """Wraps an objective function to record best-so-far after every call."""

    def __init__(self, func):
        self.func = func
        self.best = np.inf
        self.curve = []

    def __call__(self, x):
        val = float(self.func(np.asarray(x, dtype=float)))
        if val < self.best:
            self.best = val
        self.curve.append(self.best)
        return val

    def padded_curve(self, budget):
        arr = np.asarray(self.curve, dtype=float)
        if len(arr) >= budget:
            return arr[:budget]
        pad = np.full(budget - len(arr), arr[-1], dtype=float)
        return np.concatenate([arr, pad])


# ---------------------------------------------------------------------
# 3. Baseline: Standard Inertia-Weight Particle Swarm Optimization
# ---------------------------------------------------------------------
class ParticleSwarmOptimizer:
    """From-scratch PSO baseline using standard Clerc-style parameters."""

    def __init__(
        self,
        func,
        bounds,
        n_particles=40,
        max_iter=100,
        w=0.729,
        c1=1.49445,
        c2=1.49445,
        seed=None,
    ):
        self.func = func
        self.bounds = np.asarray(bounds, dtype=float)
        self.lower = self.bounds[:, 0]
        self.upper = self.bounds[:, 1]
        self.dim = len(bounds)
        self.n_particles = n_particles
        self.max_iter = max_iter
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.rng = np.random.default_rng(seed)

    def optimize(self):
        span = self.upper - self.lower
        pos = self.rng.uniform(self.lower, self.upper, size=(self.n_particles, self.dim))
        vel = self.rng.uniform(-0.1 * span, 0.1 * span, size=(self.n_particles, self.dim))

        pbest_pos = pos.copy()
        pbest_scores = np.array([self.func(p) for p in pos], dtype=float)

        gbest_idx = int(np.argmin(pbest_scores))
        gbest_pos = pbest_pos[gbest_idx].copy()
        gbest_score = float(pbest_scores[gbest_idx])

        for _ in range(self.max_iter):
            r1 = self.rng.random((self.n_particles, self.dim))
            r2 = self.rng.random((self.n_particles, self.dim))
            vel = (
                self.w * vel
                + self.c1 * r1 * (pbest_pos - pos)
                + self.c2 * r2 * (gbest_pos - pos)
            )
            pos = np.clip(pos + vel, self.lower, self.upper)

            scores = np.array([self.func(p) for p in pos], dtype=float)
            improved = scores < pbest_scores
            pbest_pos[improved] = pos[improved]
            pbest_scores[improved] = scores[improved]

            curr_best = int(np.argmin(pbest_scores))
            if pbest_scores[curr_best] < gbest_score:
                gbest_score = float(pbest_scores[curr_best])
                gbest_pos = pbest_pos[curr_best].copy()

        return gbest_pos, gbest_score


# ---------------------------------------------------------------------
# 4. Unified Optimizer Runners
# ---------------------------------------------------------------------
_DE_USES_RNG = "rng" in inspect.signature(differential_evolution).parameters


def run_swvo(func, bounds, n_agents, max_iter, seed):
    opt = SpiderWebOptimizer(
        func=func,
        bounds=bounds,
        n_spiders=n_agents,
        max_iter=max_iter,
        gamma=4.0,
        inertia=0.5,
        attraction=1.2,
        scout_ratio=0.2,
        noise_scale=0.05,
        seed=seed,
    )
    opt.optimize(record_history=False)


def run_pso(func, bounds, n_agents, max_iter, seed):
    opt = ParticleSwarmOptimizer(
        func=func,
        bounds=bounds,
        n_particles=n_agents,
        max_iter=max_iter,
        seed=seed,
    )
    opt.optimize()


def run_scipy_de(func, bounds, n_agents, max_iter, seed):
    dim = len(bounds)
    # SciPy population size is popsize * dim; scale popsize to match n_agents
    popsize_mult = max(1, n_agents // dim)
    rng_kwarg = {"rng": seed} if _DE_USES_RNG else {"seed": seed}
    differential_evolution(
        func=func,
        bounds=bounds,
        maxiter=max_iter,
        popsize=popsize_mult,
        tol=1e-12,
        atol=0.0,
        polish=False,  # Keep comparison strictly metaheuristic (no L-BFGS-B polish)
        **rng_kwarg,
    )


# ---------------------------------------------------------------------
# 5. Benchmark Execution, Markdown Table, and Convergence Plot
# ---------------------------------------------------------------------
def run_benchmark(
    dim=5,
    n_agents=40,
    max_iter=100,
    n_runs=10,
    plot_path="benchmark_comparison.png",
):
    eval_budget = n_agents * (max_iter + 1)

    problems = [
        ("Rastrigin", rastrigin, [(-5.12, 5.12)] * dim),
        ("Ackley", ackley, [(-5.0, 5.0)] * dim),
        ("Rosenbrock", rosenbrock, [(-5.0, 5.0)] * dim),
    ]

    optimizers = [
        ("SWVO (Ours)", run_swvo, "#00d4ff"),
        ("PSO", run_pso, "#ff9f1c"),
        ("SciPy DE", run_scipy_de, "#a371f7"),
    ]

    results = {}

    print(
        f"Running {dim}D benchmark | {n_runs} seeds | "
        f"Budget: {eval_budget} function evaluations per run\n"
    )
    print("| Function | Optimizer | Mean Best | Median Best | Std Dev | Avg Time (ms) |")
    print("| :--- | :--- | ---: | ---: | ---: | ---: |")

    for prob_name, func, bounds in problems:
        results[prob_name] = {}

        for opt_name, runner, color in optimizers:
            curves = []
            times_ms = []

            for seed in range(n_runs):
                tracker = EvalTracker(func)
                t0 = time.perf_counter()
                runner(tracker, bounds, n_agents, max_iter, seed)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                curves.append(tracker.padded_curve(eval_budget))
                times_ms.append(elapsed_ms)

            curves = np.vstack(curves)  # shape: (n_runs, eval_budget)
            final_scores = curves[:, -1]

            results[prob_name][opt_name] = {
                "curves": curves,
                "color": color,
            }

            print(
                f"| {prob_name} | {opt_name} | "
                f"{np.mean(final_scores):.4e} | {np.median(final_scores):.4e} | "
                f"{np.std(final_scores):.4e} | {np.mean(times_ms):.1f} |"
            )

    # Plot mean convergence + IQR band across all 3 functions
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    fig.patch.set_facecolor("#0d1117")
    x_evals = np.arange(1, eval_budget + 1)

    for ax, (prob_name, _, _) in zip(axes, problems):
        ax.set_facecolor("#0d1117")
        for opt_name, _, _ in optimizers:
            entry = results[prob_name][opt_name]
            curves = np.maximum(entry["curves"], 1e-12)
            median = np.median(curves, axis=0)
            q25 = np.percentile(curves, 25, axis=0)
            q75 = np.percentile(curves, 75, axis=0)

            ax.plot(x_evals, median, label=opt_name, color=entry["color"], lw=2.0)
            ax.fill_between(x_evals, q25, q75, color=entry["color"], alpha=0.16)

        ax.set_yscale("log")
        ax.set_title(f"{prob_name} ({dim}D)", fontsize=12, pad=10)
        ax.set_xlabel("Function Evaluations")
        ax.grid(color="#30363d", linestyle="--", linewidth=0.6)

    axes[0].set_ylabel("Best f(x)  [median & IQR, log scale]")
    axes[-1].legend(loc="upper right", fontsize=9, framealpha=0.7)

    fig.suptitle(
        f"SWVO vs. PSO vs. SciPy Differential Evolution ({dim}D, {n_runs} seeds)",
        fontsize=13,
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(plot_path, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\nSaved convergence plot to {plot_path}")


if __name__ == "__main__":
    run_benchmark()