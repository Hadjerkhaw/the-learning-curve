<div align="center">

<img src="assets/hero_banner.png" alt="The Learning Curve Banner" width="100%"/>

# The Learning Curve
### *Linear Regression & Gradient Descent from Scratch — Powered by Pure NumPy*

[![Python](https://img.shields.io/badge/Python-3.10%2B-312E81?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Pure%20Implementation-7C3AED?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualizations-F43F5E?style=for-the-badge)](https://matplotlib.org/)
[![R2](https://img.shields.io/badge/Noisy%20Fit%20R%C2%B2-0.9032-10B981?style=for-the-badge)](#actual-results--convergence-visualizations)

*Deriving analytical partial derivatives, exploring 2D MSE cost landscapes, and watching Batch Gradient Descent converge — without Scikit-learn.*

</div>

---

## Table of Contents

- [Project Overview & Mathematical Intuition](#project-overview--mathematical-intuition)
- [Optimization Loop Architecture](#optimization-loop-architecture)
- [Synthetic Datasets Used](#synthetic-datasets-used)
- [Algorithm & Gradient Derivation](#algorithm--gradient-derivation)
- [Actual Results & Convergence Visualizations](#actual-results--convergence-visualizations)
- [Installation & Execution](#installation--execution)
- [Key Findings, Limitations & Future Work](#key-findings-limitations--future-work)

---

## Project Overview & Mathematical Intuition

Before relying on high-level ML libraries, understanding how optimization actually moves parameters down an error surface is essential. **The Learning Curve** implements univariate Linear Regression from scratch in pure **NumPy** inside [`notebooks/linear_regression_from_scratch.ipynb`](notebooks/linear_regression_from_scratch.ipynb):

1. **Noiseless Intuition ($y = 2x + 1$):** Traces exact errors, the 1D cost parabola $J(w \mid b=1)$, a manual single gradient step, and full convergence.
2. **Noisy Regression ($y = 2x + 1 + \epsilon$):** Evaluates learned slope, intercept, MSE, RMSE, MAE, and $R^2$ on noisy data.
3. **Learning Rate Sensitivity:** Contrasts **optimal** (`0.01`), **divergent** (`0.1`), and **slow** (`0.0001`) step sizes.
4. **Negative-Slope Generalization ($y = -3x + 5 + \epsilon$):** Verifies convergence on negatively correlated data.

---

## Optimization Loop Architecture

```mermaid
flowchart LR
    A["Initialize Parameters<br/>w = 0.0, b = 0.0"] --> B["Forward Pass<br/>y_hat = w * X + b"]
    B --> C["Compute MSE Loss<br/>J = mean((y_hat - y)²)<br/>Finite Check"]
    C --> D["Analytical Gradients<br/>dw = (2/n) * sum(err * X)<br/>db = (2/n) * sum(err)"]
    D --> E["Parameter Update<br/>w ← w - lr * dw<br/>b ← b - lr * db"]
    E -->|"Next Epoch (1..1000)"| B

    style A fill:#312E81,color:#fff,stroke:#7C3AED
    style C fill:#7C3AED,color:#fff,stroke:#312E81
    style D fill:#F43F5E,color:#fff,stroke:#312E81
    style E fill:#10B981,color:#fff,stroke:#312E81
```

---

## Synthetic Datasets Used

| Experiment | Data-Generating Equation | Samples ($n$) | Noise ($\sigma$) | Seed |
| :--- | :--- | :---: | :---: | :---: |
| **A. Noiseless Intuition** | $y = 2x + 1$, $x \in \{1,2,3,4,5\}$ | 5 | 0 | — |
| **B & C. Noisy Positive Slope** | $y = 2x + 1 + \epsilon$, $x \in [0, 10]$ | 50 | 2.0 | `42` |
| **D. Noisy Negative Slope** | $y = -3x + 5 + \epsilon$, $x \in [0, 10]$ | 50 | 2.0 | `42` |

---

## Algorithm & Gradient Derivation

Given predictions $\hat{y}_i = w x_i + b$ and residuals $e_i = \hat{y}_i - y_i$, the Mean Squared Error cost function is:

$$J(w, b) = \frac{1}{n} \sum_{i=1}^{n} (w x_i + b - y_i)^2$$

Differentiating with respect to $w$ and $b$ yields exact batch gradients:

$$\frac{\partial J}{\partial w} = \frac{2}{n} \sum_{i=1}^{n} e_i x_i, \qquad \frac{\partial J}{\partial b} = \frac{2}{n} \sum_{i=1}^{n} e_i$$

All training, divergence detection (`np.isfinite` guard), and metric calculation (`MSE`, `RMSE`, `MAE`, `R²`) are implemented cleanly in reusable typed functions (`compute_mse`, `compute_gradients`, `fit_gradient_descent`, `evaluate_regression`).

---

## Actual Results & Convergence Visualizations

### Real-Time Convergence Animation

<div align="center">
  <img src="assets/gradient_descent.gif" alt="Gradient Descent Convergence Animation" width="88%"/>
  <br/><sub><i>Animation 1: Batch Gradient Descent (<code>lr = 0.01</code>) rotating and shifting the line onto noisy data as MSE drops from initial error to <code>3.301</code>.</i></sub>
</div>

### Summary of All Experiments (`epochs = 1000`)

| Experiment | Learning Rate | Learned $w$ | Learned $b$ | Final MSE | RMSE | $R^2$ | Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Noiseless ($y=2x+1$)** | `0.01` | `2.0039` | `0.9860` | `3.60e-05` | — | — | Converged to exact optimum |
| **Noisy ($y=2x+1+\epsilon$)** | `0.01` | `1.885` | `1.124` | `3.3006` | `1.8167` | `0.9032` | Optimal fit (`MAE = 1.4820`) |
| **Noisy — Overshooting** | `0.1` | `NaN` | `NaN` | `NaN` | — | — | Diverged due to step explosion |
| **Noisy — Under-converged** | `0.0001` | `2.000` | `0.341` | `3.4606` | `1.8603` | `0.8985` | Slow intercept convergence |
| **Negative Slope ($y=-3x+5+\epsilon$)** | `0.01` | `-3.111` | `5.094` | `3.3006` | `1.8167` | `0.9623` | Converged cleanly |

<div align="center">
  <img src="assets/cost_landscape.png" alt="Cost Landscape and 2D Trajectory" width="94%"/>
  <br/><sub><i>Figure 1: 1D cost slice <code>J(w | b=1)</code> (left) and 2D MSE contour with the gradient descent trajectory walking from <code>(0, 0)</code> to <code>(2, 1)</code> (right).</i></sub>
</div>

<br/>

<div align="center">
  <img src="assets/learning_rate_comparison.png" alt="Learning Rate Comparison" width="96%"/>
  <br/><sub><i>Figure 2: Learning rate regimes — smooth convergence (<code>0.01</code>), exponential divergence (<code>0.1</code>), and lagging intercept (<code>0.0001</code>).</i></sub>
</div>

<br/>

<div align="center">
  <img src="assets/negative_slope_fit.png" alt="Negative Slope Fit" width="88%"/>
  <br/><sub><i>Figure 3: Gradient descent converging on negatively correlated noisy data (<code>y = -3x + 5 + ε</code>).</i></sub>
</div>

---

## Installation & Execution

```bash
git clone https://github.com/Hadjerkhaw/the-learning-curve.git
cd the-learning-curve
python -m venv venv
source venv/bin/activate # On Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/linear_regression_from_scratch.ipynb
```

---

## Key Findings, Limitations & Future Work

* **Key Findings:** Gradient descent reliably recovers true underlying linear structure even under Gaussian noise, provided the learning rate lies within the stability region ($\alpha < 2 / \lambda_{\max}$ of the Hessian).
* **Limitations:** Univariate formulation only ($1$ feature), batch updates scale poorly to massive datasets without mini-batches, and unscaled features make optimal `lr` highly dependent on input magnitude.
* **Future Improvements:** Generalize to vectorized multivariate regression ($\hat{y} = Xw + b$), add learning-rate scheduling / momentum, and benchmark against closed-form Normal Equations.
