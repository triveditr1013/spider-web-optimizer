# Spider Web Vibration Optimizer (SWVO)

A lightweight, from-scratch nature-inspired optimization algorithm implemented in pure Python and NumPy. Modeled after how orb-weaver spiders sense distance-attenuated prey vibrations across silk threads, SWVO balances global exploration and local exploitation on non-convex, multimodal optimization landscapes.

![Spider Web Vibration Optimizer Demo](spider_web_opt.gif)

---

## How It Works

Each spider represents a candidate solution $\mathbf{x}_i \in [\mathbf{l}, \mathbf{u}]$ on a shared search web. At every iteration:

1. **Vibration Generation:** Better-performing spiders emit stronger source vibrations based on normalized fitness quality $q_i \in [0, 1]$:
   $$I_i = e^{2q_i} - 1$$
2. **Silk Attenuation:** Vibrations decay exponentially over Euclidean distance $d_{ij}$ (normalized by the domain diagonal $L$):
   $$V_{i \leftarrow j} = I_j \cdot \exp\left(-\gamma \left(\frac{d_{ij}}{L}\right)^2\right)$$
3. **Dynamic Roles:**
   * **Hunters (top 80%):** Follow the neighbor emitting the strongest perceived vibration among strictly better solutions, combining momentum with decaying silk-sway noise.
   * **Scouts (bottom 20%):** Take wide exploratory jumps across the web to escape local minima.
   * **Alpha Spider (current best):** Performs greedy local refinement to polish the best solution found.

---

## Installation

Clone the repository and install dependencies inside a virtual environment:

```bash
git clone [https://github.com/YOUR_USERNAME/spider-web-optimizer.git](https://github.com/YOUR_USERNAME/spider-web-optimizer.git)
cd spider-web-optimizer
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Core dependency:** `numpy`  
**Visualization & testing:** `matplotlib`, `pillow`, `pytest`

---

## Quickstart

```python
import numpy as np
from spider_optimizer import SpiderWebOptimizer

def sphere(x):
    return np.sum(x ** 2)

optimizer = SpiderWebOptimizer(
    func=sphere,
    bounds=[(-5.0, 5.0), (-5.0, 5.0)],
    n_spiders=40,
    max_iter=100,
    gamma=4.0,
    seed=42,
)

best_pos, best_score, history = optimizer.optimize()
print(f"Best Position: {best_pos}")
print(f"Best Score:    {best_score:.6f}")
```

### Generate the 2D Animation

Run the included script to optimize the 2D Rastrigin function and export `spider_web_opt.gif`:

```bash
python animate_web.py
```

---

## Hyperparameters

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `n_spiders` | `40` | Total number of spiders on the web. |
| `max_iter` | `100` | Number of optimization iterations. |
| `gamma` | `4.0` | Silk attenuation rate. Lower values favor global attraction; higher values encourage local sub-clusters. |
| `inertia` | `0.5` | Momentum weight retained from the previous hunter velocity. |
| `attraction` | `1.2` | Pull strength toward the strongest perceived vibration. |
| `scout_ratio` | `0.2` | Fraction of lowest-fitness spiders reassigned as exploratory scouts each iteration. |
| `noise_scale` | `0.05` | Initial random jitter as a fraction of the search space diagonal (decays linearly to 0). |
| `seed` | `None` | Optional integer seed for reproducible runs. |

---

## Project Structure

```text
spider-web-optimizer/
├── spider_optimizer.py     # Core SWVO algorithm (NumPy only)
├── animate_web.py          # 2D Rastrigin demo & GIF generator
├── tests/
│   └── test_optimizer.py   # Automated pytest unit tests
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Running Tests

```bash
python -m pytest -v
```

---

## Benchmark

![Benchmark Comparison](benchmark_comparison.png)

---

## License

Released under the [MIT License](LICENSE).