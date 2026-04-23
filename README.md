# PLS: Finding the Behaviorally-Relevant Subspace in Neural Population Activity

A self-contained Jupyter notebook demonstrating how **Partial Least Squares (PLS)**
finds the low-dimensional subspace of neural population activity that encodes behavior
— and how that subspace relates to the neurons and to PCA.

---

## The problem

When recording from many neurons during a motor task, the population activity is
high-dimensional but lies on a low-dimensional manifold. The standard approach —
**PCA** — finds the directions of maximum variance, but variance and behavioral
relevance are not the same thing.

This notebook builds a synthetic dataset with known structure so every step can be
verified against ground truth.

**Data structure:**

| Latent signal | Amplitude | Relationship to behavior |
|---------------|-----------|--------------------------|
| Behavioral oscillation (sin φ, cos φ) | 1.5 | **Drives behavior** |
| Slow motor-preparation ramps | 4.5 / 3.5 | None — high variance, dominates PCA |
| Band-limited motor noise | 2.5 | None |
| Independent noise | 0.8–1.2 | None |

The behavioral signal is a frequency-modulated oscillation (speed changes over time).
The behavioral dims have **lower variance** than the ramp signals, so PCA ranks them
behind the ramps.

![Setup](figs/fig1_setup.png)

*Top: neural activity heatmap (80 neurons). Middle: the two-dimensional behavioral
signal (sin/cos of a phase-modulated oscillation). Bottom: ramp signals (high amplitude)
vs the behavioral signal (moderate amplitude) — ramps dominate PCA.*

---

## Why PCA isn't enough

PCA fails in two distinct ways.

**Problem 1 — Ramp masking.** The high-amplitude ramp signals occupy PC1 and PC2.
The behavioral signal lands in lower-ranked PCs.

**Problem 2 — Within-subspace rotation.** Even after identifying the correct two PCs
that carry the behavioral signal, neither PC directly predicts behavior. The behavioral
readout is a **55° rotation** of those two PC axes:

$$Y_0 = \sin(\varphi - 55^\circ), \qquad Y_1 = \cos(\varphi - 55^\circ)$$

The neural data encodes sin φ and cos φ through the PC axes, but behavior is measured
in a rotated frame. A single PC can predict at most cos²(55°) ≈ 0.33 of behavioral
variance — you need a linear combination.

![PCA problems](figs/fig2_pca_problems.png)

*Left: variance explained (blue bars) vs behavioral R² (red line) per PC. The dashed
orange line marks the cos²(55°) ceiling for any single PC. Middle: the best individual
behavioral PC against Y₀ — limited by the rotation. Right: the two behavioral PCs trace
a clean circle, but the Y axes (red/orange arrows) are rotated 55° relative to the PC axes.*

---

## What PLS does

**PLSRegression** finds weight vectors in PC space that maximise covariance with the
behavioral signal Y:

$$\mathbf{w}_d = \arg\max_{\|\mathbf{w}\|=1} \text{Cov}(X_{PC}\,\mathbf{w},\, Y)$$

By optimising for co-variance with Y (rather than variance of X), PLS solves both problems
simultaneously:

- **Problem 1**: ramp PCs have near-zero covariance with Y, so PLS ignores them
- **Problem 2**: PLS finds the linear combination of behavioral PCs that aligns with Y,
  recovering the rotation

The PLS scores trace a circular trajectory in 2D, and the predicted behavioral signal
matches the true signal across the full recording including the changing oscillation speed.

![PLS solution](figs/fig3_pls_solution.png)

*Left: PLS scores form a circle colored by time — the behavioral oscillation is recovered.
Right: PLS-predicted signal (dashed) overlaid on the true behavioral signal (solid) for
both dimensions. The frequency modulation is tracked accurately.*

---

## Relating PLS back to PCs and neurons

Once PLS finds the behavioral subspace, the solution can be expressed in two useful ways.

**In PC space** — `W_pls_pc` (K × D): each PLS component is a weighted sum of PCs.
Because of the 55° rotation, both behavioral PCs get non-zero weight (with relative
magnitudes proportional to cos θ and sin θ). The ramp and noise PCs get near-zero weight.

**In neuron space** — `W_pls_neurons = V_pca.T @ W_pls_pc` (N × D): maps the PLS
weights back to individual neurons. This gives the per-neuron tuning coefficient for the
behavioral subspace.

$$t_d = X_{PC}\,\mathbf{w}_d^{PC} = X_c\,\underbrace{V^\top \mathbf{w}_d^{PC}}_{\mathbf{w}_d^{\text{neuron}}}$$

![PLS anatomy](figs/fig4_pls_anatomy.png)

*Left: PLS component 1 weights in PC space — two PCs contribute (the rotation signature).
Middle: ground-truth behavioral direction in PC space for comparison.
Right: per-neuron PLS weights vs ground-truth weights (r ≈ 1).*

---

## Notebook contents

| Section | What it covers |
|---------|----------------|
| **1. Data generation** | Frequency-modulated oscillation, rotation by θ, ramp/noise latents, neural weight matrix |
| **2. PCA** | Variance spectrum, behavioral R² per PC, phase-plane of top PCs, the rotation problem visualised |
| **3. PLS** | Fitting, prediction scatter + time-series, phase plane of scores, recovery of rotation |
| **4. PLS ↔ PCs** | `W_pls_pc` bar charts vs ground truth, per-PC contribution summary |
| **5. PLS ↔ Neurons** | Neuron-weight scatter and sorted profiles vs ground truth |
| **6. Subspace angles** | Principal angles for PLS vs top-variance PCs vs R²-selected PCs |
| **7. Summary figure** | Six-panel overview of the full pipeline |

---

## Running the notebook

```bash
# Clone
git clone https://github.com/briandepasquale/PLS-Movement.git
cd PLS-Movement

# Create environment
python3 -m venv .venv
source .venv/bin/activate
pip install numpy matplotlib scikit-learn scipy jupyter ipykernel

# Register kernel and launch
python -m ipykernel install --user --name pls-movement --display-name "PLS Movement"
jupyter notebook PLS.ipynb
```

Dependencies: `numpy`, `matplotlib`, `scikit-learn`, `scipy`, `jupyter`.
# Section 8 — Time-varying rotation with GP-regularized frequency

An extension to the PLS-Movement demo: what if the behavioral oscillation is
frequency-modulated? The rotation plane found by PLS may still be fixed, but
the angular velocity varies smoothly in time.

## The model

Within the behavioral 2-plane, assume the latent state rotates at a
time-varying angular rate:

$$\dot{x}(t) = \omega(t)\, J\, x(t), \qquad J = \begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix}$$

Equivalently, working in phase coordinates $x = (\cos\phi, \sin\phi)$:

$$\dot\phi(t) = \omega(t), \qquad \log\omega(t) \sim \mathcal{GP}(\mu, k_\theta)$$

The log-parameterization keeps $\omega > 0$ and makes smoothness multiplicative
— the natural scale for frequency.

## Two-step estimator

1. Project neural activity into the 2-plane (via PLS or PCA).
2. Recover phase: `phi_hat = np.unwrap(np.arctan2(score_2, score_1))`.
3. Differentiate numerically: `omega_hat = np.gradient(phi_hat, dt)`.
4. Fit a GP (Matérn-3/2) to `log(omega_hat)` to get a smooth posterior.

This is the quick version — the noise model on the derivative is wrong, so the
uncertainty bands are indicative rather than calibrated. The principled
version is variational inference on $\phi(t)$ with a GP prior on $\log\omega$.

## The fixed-plane check

If the rotation plane is genuinely fixed and only $\omega$ varies, then re-
estimating the top-2 PC plane in sliding time windows should return the same
plane regardless of the local frequency. Quantified via principal subspace
angles between each window's local plane and the global plane.

On this synthetic dataset: **mean principal angles of 1.4° and 2.2°, max
4.6°**, across 36 two-second windows spanning $\omega \in [2, 9]$ rad/s. The
only systematic deviation is a modest increase in $\theta_2$ in the slowest
windows, where fewer oscillation cycles fall within the 2-s estimation window
— a finite-sample effect, not a plane rotation.

![tvjPCA+GP](figs/fig5_tvjpca_gp.png)

*Top: scores in the 2-plane — FM structure visible as stretching around t≈15s.
Middle: GP posterior on $\omega(t)$ tracks the true FM profile (r = 0.99).
Row 3: fast and slow regimes trace the same circle in the rotation plane.
Bottom: principal subspace angles stay below 5° everywhere, confirming a
fixed rotation plane.*

## Running

```bash
python tvjpca_demo.py
```

Dependencies: `numpy`, `matplotlib`, `scikit-learn`.
