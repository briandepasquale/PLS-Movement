"""
Static jPCA sanity check.

A standard static jPCA fit assumes:
    dx/dt = M x,   M = -M^T,   M constant in time.

When the true generative model has either a time-varying rate (Model 1) or
a rotating plane (Model 2), a static fit is misspecified. How badly, and in
what characteristic way? This script quantifies the mismatch.

Metrics per dataset:
 - best constant omega from the static fit (eigenvalue magnitude of M_hat)
 - reconstruction residual sigma under static jPCA vs dynamic fits (M1, M2)
 - time-resolved residual (where in the trial does static jPCA break?)
 - principal angle between the static plane and the true local plane(s)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import expm

rng = np.random.default_rng(0)

# ---------------------------------------------------------------------------
# Shared setup, matching model_comparison.py
# ---------------------------------------------------------------------------
T = 2000
dt = 0.01
t = np.arange(T) * dt
N = 40
noise_sigma = 0.3

def generate_model1():
    omega_true = 2.0 * np.pi * (1.0 + 0.8 * np.sin(2 * np.pi * t / t[-1]))
    phi = np.cumsum(omega_true) * dt
    x = np.stack([np.cos(phi), np.sin(phi)], axis=1)
    Q, _ = np.linalg.qr(rng.standard_normal((N, 2)))
    A = Q * 3.0
    Y = x @ A.T + noise_sigma * rng.standard_normal((T, N))
    return Y, {"omega_true": omega_true, "phi_true": phi,
               "U_true": Q, "kind": "Model 1"}

def generate_model2():
    omega_0 = 2.0 * np.pi * 1.5
    phi = omega_0 * t
    x = np.stack([np.cos(phi), np.sin(phi)], axis=1)
    Q_full, _ = np.linalg.qr(rng.standard_normal((N, 3)))
    a, b, c = Q_full[:, 0], Q_full[:, 1], Q_full[:, 2]
    theta = np.deg2rad(30) * (t / t[-1])
    U_time = np.zeros((T, N, 2))
    U_time[:, :, 0] = a[None, :]
    U_time[:, :, 1] = (np.cos(theta)[:, None] * b[None, :]
                       + np.sin(theta)[:, None] * c[None, :])
    amp = 3.0
    Y = amp * np.einsum("tnk,tk->tn", U_time, x) + noise_sigma * rng.standard_normal((T, N))
    return Y, {"omega_0": omega_0, "phi_true": phi,
               "U_time_true": U_time, "kind": "Model 2"}

# ---------------------------------------------------------------------------
# Static jPCA fit
#
# Standard procedure:
#   1. Reduce to a k-dimensional PC space (here k=2, so PC space = rotation plane).
#   2. Fit a skew-symmetric matrix M (here 2x2) to the discretized dynamics
#      via least squares on dX = X M^T with the skew-symmetry constraint.
#   3. Extract the rotation frequency from the imaginary parts of M's eigenvalues.
# ---------------------------------------------------------------------------
def fit_static_jpca(Y, k=2):
    Yc = Y - Y.mean(0)
    _, _, Vt = np.linalg.svd(Yc, full_matrices=False)
    U_hat = Vt[:k].T                                       # N x k
    X = Yc @ U_hat                                         # T x k
    # Finite-difference derivative
    dX = np.gradient(X, dt, axis=0)
    # Least-squares skew-symmetric fit: min || dX - X M^T ||_F^2  s.t. M = -M^T
    # Unconstrained LS: M_ls = (X^T X)^{-1} X^T dX, then antisymmetrize.
    # For k=2, this reduces to estimating a single scalar omega.
    M_ls = np.linalg.lstsq(X, dX, rcond=None)[0]           # k x k, satisfies dX ~ X M_ls
    M_hat = 0.5 * (M_ls - M_ls.T)                          # project onto skew-symmetric
    # Rotation frequency = imaginary part of eigenvalues
    eigs = np.linalg.eigvals(M_hat)
    omega_hat = np.abs(eigs.imag).max()
    # Reconstruction: integrate dx/dt = M x from initial condition
    X_recon = np.zeros_like(X)
    X_recon[0] = X[0]
    # Use matrix exponential step for accuracy
    step = expm(M_hat * dt)
    for i in range(1, len(X)):
        X_recon[i] = step @ X_recon[i - 1]
    Y_recon = X_recon @ U_hat.T + Y.mean(0)
    return {"U_hat": U_hat, "M_hat": M_hat, "omega_hat": omega_hat,
            "X": X, "X_recon": X_recon, "Y_recon": Y_recon}

def residual_series(Y, Y_fit):
    """Per-time-step RMS residual across neurons."""
    return np.sqrt(((Y - Y_fit) ** 2).mean(axis=1))

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
print("=" * 70)
print("Static jPCA fit applied to M1-data and M2-data")
print("=" * 70)

datasets = {"M1-data": generate_model1(), "M2-data": generate_model2()}
results = {}
for name, (Y, meta) in datasets.items():
    fit = fit_static_jpca(Y)
    resid = residual_series(Y, fit["Y_recon"])
    sigma_total = np.sqrt(np.var(Y - fit["Y_recon"]))
    if meta["kind"] == "Model 1":
        omega_ref = meta["omega_true"].mean()
        omega_label = rf"mean $\omega$ = {omega_ref:.2f}"
    else:
        omega_ref = meta["omega_0"]
        omega_label = rf"$\omega_0$ = {omega_ref:.2f}"
    print(f"\n{name} (truth: {meta['kind']}):")
    print(f"  static jPCA omega_hat = {fit['omega_hat']:.3f} rad/s   "
          f"(truth: {omega_label})")
    print(f"  reconstruction residual sigma = {sigma_total:.3f}   "
          f"(noise floor: {noise_sigma})")
    results[name] = {"Y": Y, "meta": meta, "fit": fit,
                     "resid": resid, "sigma": sigma_total}

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(4, 2, figsize=(12, 11), constrained_layout=True)

for col, name in enumerate(["M1-data", "M2-data"]):
    R = results[name]
    Y = R["Y"]; meta = R["meta"]; fit = R["fit"]

    # Row 0: scores (true PC projection) vs static-jPCA reconstruction of scores
    ax = axes[0, col]
    ax.plot(t, fit["X"][:, 0], "C0", lw=0.6, alpha=0.7, label="data PC1")
    ax.plot(t, fit["X"][:, 1], "C1", lw=0.6, alpha=0.7, label="data PC2")
    ax.plot(t, fit["X_recon"][:, 0], "k-", lw=0.8, alpha=0.8,
            label="static jPCA recon PC1")
    ax.plot(t, fit["X_recon"][:, 1], "k--", lw=0.8, alpha=0.8,
            label="static jPCA recon PC2")
    ax.set_title(f"{name}  (truth: {meta['kind']})\n"
                 f"static jPCA $\\hat\\omega = {fit['omega_hat']:.2f}$ rad/s",
                 fontsize=10)
    ax.set_xlabel("time (s)")
    ax.legend(loc="upper right", frameon=False, fontsize=7, ncol=2)
    ax.set_ylim(-5, 7)

    # Row 1: trajectory in plane, data vs reconstruction
    ax = axes[1, col]
    ax.plot(fit["X"][:, 0], fit["X"][:, 1], "C0", lw=0.3, alpha=0.5,
            label="data")
    ax.plot(fit["X_recon"][:, 0], fit["X_recon"][:, 1], "k", lw=0.8,
            label="static jPCA recon")
    ax.set_aspect("equal")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.set_title("Trajectory in plane", fontsize=10)
    ax.legend(loc="upper right", frameon=False, fontsize=8)

    # Row 2: per-timestep residual; overlay truth for context
    ax = axes[2, col]
    ax.plot(t, R["resid"], "k-", lw=0.8, label=r"static jPCA residual")
    ax.axhline(noise_sigma, color="gray", ls="--", lw=0.8,
               label="noise floor")
    ax.set_xlabel("time (s)"); ax.set_ylabel("RMS residual")
    ax.set_title(f"Reconstruction residual over time "
                 f"(total $\\sigma$ = {R['sigma']:.2f})", fontsize=10)
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    ax.set_ylim(0, max(1.2, R["resid"].max() * 1.1))

    # Row 3: interpretive overlay
    # For M1-data: show true omega(t) vs static fit (flat line)
    # For M2-data: show principal angle between static plane and true U(t)
    ax = axes[3, col]
    if meta["kind"] == "Model 1":
        ax.plot(t, meta["omega_true"], "k-", lw=1.5, label=r"true $\omega(t)$")
        ax.axhline(fit["omega_hat"], color="C3", ls=":", lw=2,
                   label=fr"static $\hat\omega = {fit['omega_hat']:.2f}$")
        ax.set_ylabel(r"$\omega$ (rad/s)")
        ax.set_title("Static fit collapses FM to a single rate", fontsize=10)
        ax.set_ylim(0, 15)
    else:
        # Principal angle between fit["U_hat"] and true U(t)
        U_fit = fit["U_hat"]
        U_true = meta["U_time_true"]
        ang = np.zeros(T)
        for k in range(T):
            M = U_fit.T @ U_true[k]
            s = np.linalg.svd(M, compute_uv=False)
            s = np.clip(s, -1, 1)
            ang[k] = np.degrees(np.arccos(s.min()))       # larger of 2 angles
        ax.plot(t, ang, "C3-", lw=1.2, label=r"angle(static plane, true $U(t)$)")
        ax.set_ylabel("principal angle (deg)")
        ax.set_title("True plane drifts away from the static fit", fontsize=10)
        ax.set_ylim(0, 20)
    ax.set_xlabel("time (s)")
    ax.legend(loc="upper right", frameon=False, fontsize=8)

plt.savefig("/home/claude/static_jpca_mismatch.png", dpi=140, bbox_inches="tight")
print(f"\nSaved figure to /home/claude/static_jpca_mismatch.png")
