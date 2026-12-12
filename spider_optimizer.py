import numpy as np


class SpiderWebOptimizer:
    """
    Spider Web Vibration Optimizer (SWVO)
    A nature-inspired metaheuristic modeled after orb-weaver spiders
    sensing distance-attenuated prey vibrations across silk threads.
    """

    def __init__(
        self,
        func,
        bounds,
        n_spiders=40,
        max_iter=100,
        gamma=4.0,
        inertia=0.5,
        attraction=1.2,
        scout_ratio=0.2,
        noise_scale=0.05,
        seed=None,
    ):
        """
        Parameters
        ----------
        func : callable
            Objective function to minimize: f(x) -> float, where x has shape (D,).
        bounds : list of (low, high) tuples
            Search space bounds for each dimension.
        n_spiders : int
            Total number of spiders on the web.
        max_iter : int
            Number of optimization iterations.
        gamma : float
            Vibration attenuation rate over silk distance (higher = more local).
        inertia : float
            Velocity momentum for hunter spiders.
        attraction : float
            Pull strength toward the strongest perceived vibration.
        scout_ratio : float
            Fraction of lowest-fitness spiders assigned to explore as scouts.
        noise_scale : float
            Initial random jitter as a fraction of domain size.
        seed : int or None
            Random seed for reproducibility.
        """
        self.func = func
        self.bounds = np.asarray(bounds, dtype=float)
        self.lower = self.bounds[:, 0]
        self.upper = self.bounds[:, 1]
        self.dim = len(bounds)
        self.domain_diag = np.linalg.norm(self.upper - self.lower)

        self.n_spiders = n_spiders
        self.max_iter = max_iter
        self.gamma = gamma
        self.inertia = inertia
        self.attraction = attraction
        self.n_scouts = max(1, int(n_spiders * scout_ratio))
        self.noise_scale = noise_scale
        self.rng = np.random.default_rng(seed)

    def _evaluate(self, positions):
        return np.array([self.func(p) for p in positions], dtype=float)

    def optimize(self, record_history=True):
        # 1. Initialize spiders randomly across the web
        positions = self.rng.uniform(
            self.lower, self.upper, size=(self.n_spiders, self.dim)
        )
        velocities = np.zeros_like(positions)
        scores = self._evaluate(positions)

        best_idx = int(np.argmin(scores))
        best_pos = positions[best_idx].copy()
        best_score = float(scores[best_idx])

        history = {
            "positions": [],
            "targets": [],
            "scout_mask": [],
            "best_pos": [],
            "best_score": [],
        }

        for t in range(self.max_iter):
            # 2. Compute normalized quality and vibration source intensities
            f_best = np.min(scores)
            f_worst = np.max(scores)
            quality = (f_worst - scores) / (f_worst - f_best + 1e-12)
            intensity = np.exp(2.0 * quality) - 1.0  # shape: (N,)

            # 3. Pairwise distances and attenuated vibrations V[i, j]
            diff = positions[:, None, :] - positions[None, :, :]
            dist = np.linalg.norm(diff, axis=2)  # shape: (N, N)
            vibrations = intensity[None, :] * np.exp(
                -self.gamma * (dist / (self.domain_diag + 1e-12)) ** 2
            )

            # Spiders only follow strictly better spiders
            better_mask = scores[None, :] < scores[:, None]
            masked_vib = np.where(better_mask, vibrations, -1.0)
            target_indices = np.argmax(masked_vib, axis=1)
            has_better = np.any(better_mask, axis=1)

            # Fallback: best spider(s) target themselves
            target_indices = np.where(
                has_better, target_indices, np.arange(self.n_spiders)
            )

            # 4. Dynamic role assignment: worst spiders become scouts
            ranked_indices = np.argsort(scores)
            scout_indices = ranked_indices[-self.n_scouts :]
            scout_mask = np.zeros(self.n_spiders, dtype=bool)
            scout_mask[scout_indices] = True
            alpha_idx = ranked_indices[0]

            # Record snapshot before moving
            if record_history:
                history["positions"].append(positions.copy())
                history["targets"].append(target_indices.copy())
                history["scout_mask"].append(scout_mask.copy())
                history["best_pos"].append(best_pos.copy())
                history["best_score"].append(best_score)

            # Linearly decaying exploration noise
            decay = 1.0 - (t / self.max_iter)
            sigma = self.noise_scale * self.domain_diag * decay

            # 5. Update Hunters (glide toward strongest vibration)
            hunter_mask = ~scout_mask
            hunter_mask[alpha_idx] = False

            if np.any(hunter_mask):
                r = self.rng.random((np.sum(hunter_mask), self.dim))
                noise = self.rng.normal(0.0, sigma, size=(np.sum(hunter_mask), self.dim))
                targets = positions[target_indices[hunter_mask]]

                velocities[hunter_mask] = (
                    self.inertia * velocities[hunter_mask]
                    + self.attraction * r * (targets - positions[hunter_mask])
                    + noise
                )
                positions[hunter_mask] = np.clip(
                    positions[hunter_mask] + velocities[hunter_mask],
                    self.lower,
                    self.upper,
                )

            # 6. Update Scouts (wide exploration to escape local optima)
            scout_step = self.rng.normal(
                0.0, sigma * 3.0, size=(self.n_scouts, self.dim)
            )
            anchors = np.where(
                self.rng.random((self.n_scouts, 1)) < 0.5,
                best_pos,
                positions[scout_mask],
            )
            positions[scout_mask] = np.clip(
                anchors + scout_step, self.lower, self.upper
            )
            velocities[scout_mask] = 0.0

            # 7. Alpha Spider (greedy local refinement)
            candidate = np.clip(
                positions[alpha_idx] + self.rng.normal(0.0, sigma * 0.5, size=self.dim),
                self.lower,
                self.upper,
            )
            if self.func(candidate) < scores[alpha_idx]:
                positions[alpha_idx] = candidate

            # 8. Re-evaluate colony
            scores = self._evaluate(positions)
            curr_best_idx = int(np.argmin(scores))
            if scores[curr_best_idx] < best_score:
                best_score = float(scores[curr_best_idx])
                best_pos = positions[curr_best_idx].copy()

        return best_pos, best_score, history