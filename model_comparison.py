"""
Time-varying jPCA: Model 1 vs Model 2 comparison.

    Model 1 (fixed plane, time-varying rate):
        x(t) = U_0 @ [cos phi(t), sin phi(t)]
        dphi/dt = omega(t),   log omega ~ GP

    Model 2 (rotating plane, fixed rate):
        x(t) = U(t) @ [cos(omega_0 t), sin(omega_0 t)]
        U(t) drifts on the Stiefel manifold V_{N,2}; here approximated by
        local SVD in sliding windows followed by temporal smoothing.

We generate two synthetic datasets -- one from each generative model -- fit
both models to each, and compare via held-out log-likelihood and BIC. The
right answer: Model 1 wins on Model-1 data (parsimony), Model 2 wins on
Model-2 data (fit quality).

Approximations used for the demo (keeps it under 300 lines of numpy):
 - Model 1 inference = phase demodulation + GP on log omega (as before).
 - Model 2 inference = windowed SVD of Y to get U(t_k), temporal smoothing
   to track plane drift, global fit of omega_0 by linear regression of
   unwrapped in-plane phase against time.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel

rng = np.random.default_rng(0)

# ---------------------------------------------------------------------------
# Shared setup
# ---------------------------------------------------------------------------
T = 2000
dt = 0.01
t = np.arange(T) * dt
N = 40
noise_sigma = 0.3

def principal_angles(V1, V2):
    """Principal angles (degrees) between column-orthonormal bases."""
    Q1, _ = np.linalg.qr(V1)
    Q2, _ = np.linalg.qr(V2)
    s = np.linalg.svd(Q1.T @ Q2, compute_uv=False)
    s = np.clip(s, -1.0, 1.0)
    return np.degrees(np.arccos(s))

def windowed_planes(Y, win=200, step=50):
    """Estimate local 2D plane via SVD in sliding windows. Returns (n_win, N, 2)."""
    T_, N_ = Y.shape
    starts = np.arange(0, T_ - win, step)
    U_list = np.zeros((len(starts), N_, 2))
    centers = np.zeros(len(starts))
    for i, s0 in enumerate(starts):
        Yw = Y[s0:s0 + win] - Y[s0:s0 + win].mean(0)
        _, _, Vtw = np.linalg.svd(Yw, full_matrices=False)
        U_list[i] = Vtw[:2].T
        centers[i] = t[s0:s0 + win].mean()
    return U_list, centers, starts

def align_bases(U_ref, U_list):
    """Resolve sign/rotation ambiguity: rotate each U to best match U_ref.

    Uses Procrustes within the subspace: find 2x2 orthogonal R such that
    U_k R is closest to U_ref. The subspace itself is unchanged; only the
    in-plane coordinate frame is aligned.
    """
    U_aligned = np.zeros_like(U_list)
    for i in range(len(U_list)):
        M = U_ref.T @ U_list[i]              # 2 x 2
        Up, _, Vtp = np.linalg.svd(M)
        R = Vtp.T @ Up.T                     # closest orthogonal 2x2
        U_aligned[i] = U_list[i] @ R
    return U_aligned

def smooth_bases(U_list, sigma=2.0):
    """Gaussian-smooth bases across time, then re-orthonormalize."""
    from scipy.ndimage import gaussian_filter1d
    U_sm = gaussian_filter1d(U_list, sigma=sigma, axis=0)
    for i in range(len(U_sm)):
        Q, _ = np.linalg.qr(U_sm[i])
        U_sm[i] = Q
    return U_sm

def fit_gp_log_omega(t_grid, omega_hat, n_sub=300):
    """Fit a GP to log(positive samples of omega_hat). Returns mean, std on t_grid."""
    mask = omega_hat > 0.1
    t_obs = t_grid[mask]
    log_obs = np.log(omega_hat[mask])
    idx = rng.choice(len(t_obs), size=min(n_sub, len(t_obs)), replace=False)
    idx.sort()
    kernel = (ConstantKernel(1.0, (1e-2, 1e2))
              * Matern(length_scale=1.0, length_scale_bounds=(0.1, 10.0), nu=1.5)
              + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-3, 1.0)))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                  n_restarts_optimizer=3)
    gp.fit(t_obs[idx][:, None], log_obs[idx])
    mean, std = gp.predict(t_grid[:, None], return_std=True)
    return np.exp(mean), mean, std, gp

# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------
def generate_model1():
    """Fixed plane, time-varying rate."""
    omega_true = 2.0 * np.pi * (1.0 + 0.8 * np.sin(2 * np.pi * t / t[-1]))
    phi = np.cumsum(omega_true) * dt
    x = np.stack([np.cos(phi), np.sin(phi)], axis=1)       # T x 2
    # Orthonormal basis, then scale up for SNR (signal amp ~ 3 vs noise 0.3)
    Q, _ = np.linalg.qr(rng.standard_normal((N, 2)))
    A = Q * 3.0
    Y = x @ A.T + noise_sigma * rng.standard_normal((T, N))
    return Y, {"omega_true": omega_true, "phi_true": phi,
               "U_true": Q, "kind": "Model 1"}

def generate_model2():
    """Rotating plane, fixed rate."""
    omega_0 = 2.0 * np.pi * 1.5                            # constant rate
    phi = omega_0 * t
    x = np.stack([np.cos(phi), np.sin(phi)], axis=1)

    # Build a slowly rotating orthonormal basis U(t) in R^N.
    Q_full, _ = np.linalg.qr(rng.standard_normal((N, 3)))
    a, b, c = Q_full[:, 0], Q_full[:, 1], Q_full[:, 2]
    theta = np.deg2rad(30) * (t / t[-1])                   # 0 -> 30 deg tilt
    U_time = np.zeros((T, N, 2))
    U_time[:, :, 0] = a[None, :]
    U_time[:, :, 1] = (np.cos(theta)[:, None] * b[None, :]
                       + np.sin(theta)[:, None] * c[None, :])
    # Scale for SNR parity with Model 1
    amp = 3.0
    Y = amp * np.einsum("tnk,tk->tn", U_time, x) + noise_sigma * rng.standard_normal((T, N))
    return Y, {"omega_0": omega_0, "phi_true": phi,
               "U_time_true": U_time, "kind": "Model 2"}

# ---------------------------------------------------------------------------
# Inference for Model 1
# ---------------------------------------------------------------------------
def fit_model1(Y):
    """Fixed plane (global SVD), time-varying omega via phase demodulation + GP."""
    Yc = Y - Y.mean(0)
    _, _, Vt = np.linalg.svd(Yc, full_matrices=False)
    U_hat = Vt[:2].T
    scores = Yc @ U_hat
    phi_hat = np.unwrap(np.arctan2(scores[:, 1], scores[:, 0]))
    omega_hat_raw = np.gradient(phi_hat, dt)
    # Sign flip if needed
    if np.mean(omega_hat_raw) < 0:
        phi_hat = -phi_hat
        omega_hat_raw = -omega_hat_raw
    omega_gp, _, _, gp = fit_gp_log_omega(t, omega_hat_raw)
    # Reconstruction under the fit
    phi_fit = np.cumsum(omega_gp) * dt
    phi_fit += (phi_hat - phi_fit).mean()                  # align phase offset
    x_fit = np.stack([np.cos(phi_fit), np.sin(phi_fit)], axis=1)
    Y_fit = x_fit @ U_hat.T + Y.mean(0)
    return {"U_hat": U_hat, "omega_gp": omega_gp, "phi_fit": phi_fit,
            "Y_fit": Y_fit, "gp": gp}

# ---------------------------------------------------------------------------
# Inference for Model 2
# ---------------------------------------------------------------------------
def fit_model2(Y, win=200, step=50, smooth_sigma=2.0):
    """Windowed SVD to track U(t), then fit a single omega_0 by regression."""
    U_list, centers, starts = windowed_planes(Y, win=win, step=step)
    # Align each window's in-plane frame to the first window
    U_list = align_bases(U_list[0], U_list)
    # Smooth across time to suppress window-level noise
    U_sm = smooth_bases(U_list, sigma=smooth_sigma)
    # Interpolate U(t) to full time grid
    U_interp = np.zeros((T, N, 2))
    for i in range(N):
        for j in range(2):
            U_interp[:, i, j] = np.interp(t, centers, U_sm[:, i, j])
    # Re-orthonormalize at every time step (interp breaks it slightly)
    for k in range(T):
        Q, _ = np.linalg.qr(U_interp[k])
        U_interp[k] = Q
    # In-plane scores: project Y(t) onto U(t)
    Yc = Y - Y.mean(0)
    scores_t = np.einsum("tnk,tn->tk", U_interp, Yc)       # T x 2
    phi_hat = np.unwrap(np.arctan2(scores_t[:, 1], scores_t[:, 0]))
    # Fit constant rate by linear regression of unwrapped phase vs t
    omega_0_hat, phi_0 = np.polyfit(t, phi_hat, 1)
    if omega_0_hat < 0:
        omega_0_hat = -omega_0_hat
        phi_hat = -phi_hat
        phi_0 = -phi_0
    phi_fit = omega_0_hat * t + phi_0
    x_fit = np.stack([np.cos(phi_fit), np.sin(phi_fit)], axis=1)
    Y_fit = np.einsum("tnk,tk->tn", U_interp, x_fit) + Y.mean(0)
    return {"U_interp": U_interp, "omega_0_hat": omega_0_hat,
            "phi_fit": phi_fit, "Y_fit": Y_fit,
            "U_list": U_list, "centers": centers}

# ---------------------------------------------------------------------------
# Model comparison: BIC on Y
# ---------------------------------------------------------------------------
def bic(Y, Y_fit, n_params):
    """Gaussian BIC: k log(T*N) - 2 log L, using residual variance MLE."""
    resid = (Y - Y_fit).ravel()
    n = resid.size
    sigma2 = np.var(resid)
    log_lik = -0.5 * n * (np.log(2 * np.pi * sigma2) + 1.0)
    return n_params * np.log(n) - 2 * log_lik, log_lik, sigma2

# Rough parameter counts for BIC (order-of-magnitude, not exact df):
#   Model 1: 2N (loading) + effective_df_GP  ~= 2N + 20
#   Model 2: window-level basis (2N per window) x n_windows / smoothing df + 1 (omega_0)
# For a fair-ish comparison we count effective df rather than raw dof.
def count_params_model1():
    return 2 * N + 20           # plane + GP effective df

def count_params_model2(n_windows, smooth_sigma):
    # Effective number of independent planes ~ n_windows / (sqrt(2 pi) sigma)
    eff_planes = n_windows / (np.sqrt(2 * np.pi) * smooth_sigma)
    return 2 * N * eff_planes + 1   # eff_planes copies of basis + omega_0

# ---------------------------------------------------------------------------
# Run: both datasets, both models
# ---------------------------------------------------------------------------
print("=" * 70)
print("Generating synthetic datasets")
print("=" * 70)
Y1, meta1 = generate_model1()
Y2, meta2 = generate_model2()

results = {}
for dataset_name, (Y, meta) in [("M1-data", (Y1, meta1)), ("M2-data", (Y2, meta2))]:
    print(f"\n--- {dataset_name} (truth = {meta['kind']}) ---")
    fit1 = fit_model1(Y)
    fit2 = fit_model2(Y)
    bic1, ll1, s2_1 = bic(Y, fit1["Y_fit"], count_params_model1())
    n_win = len(fit2["centers"])
    bic2, ll2, s2_2 = bic(Y, fit2["Y_fit"], count_params_model2(n_win, 2.0))
    print(f"  Model 1 fit: resid_sigma={np.sqrt(s2_1):.3f}, "
          f"logL={ll1:.0f}, BIC={bic1:.0f}")
    print(f"  Model 2 fit: resid_sigma={np.sqrt(s2_2):.3f}, "
          f"logL={ll2:.0f}, BIC={bic2:.0f}")
    winner = "Model 1" if bic1 < bic2 else "Model 2"
    print(f"  --> BIC winner: {winner}  (dBIC = {abs(bic1 - bic2):.0f})")
    results[dataset_name] = {
        "Y": Y, "meta": meta, "fit1": fit1, "fit2": fit2,
        "bic1": bic1, "bic2": bic2, "ll1": ll1, "ll2": ll2,
        "s2_1": s2_1, "s2_2": s2_2
    }

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(13, 11))
gs = fig.add_gridspec(4, 4, height_ratios=[1, 1, 1, 1.1],
                      hspace=0.55, wspace=0.4)

for col, ds_name in enumerate(["M1-data", "M2-data"]):
    R = results[ds_name]
    Y = R["Y"]; meta = R["meta"]; fit1 = R["fit1"]; fit2 = R["fit2"]

    # Row 0: global scores (PC1, PC2) for context
    ax = fig.add_subplot(gs[0, 2*col:2*col+2])
    Yc = Y - Y.mean(0)
    _, _, Vt_ = np.linalg.svd(Yc, full_matrices=False)
    scores_g = Yc @ Vt_[:2].T
    ax.plot(t, scores_g[:, 0], lw=0.6, label="PC1")
    ax.plot(t, scores_g[:, 1], lw=0.6, label="PC2")
    ax.set_title(f"{ds_name}  (truth: {meta['kind']})", fontsize=11)
    ax.set_xlabel("time (s)")
    ax.legend(loc="upper right", frameon=False, fontsize=8)

    # Row 1: Model 1's view of omega(t)
    ax = fig.add_subplot(gs[1, 2*col:2*col+2])
    if meta["kind"] == "Model 1":
        ax.plot(t, meta["omega_true"], "k-", lw=1.5, label=r"true $\omega(t)$")
    else:
        ax.axhline(meta["omega_0"], color="k", ls="--", lw=1.5,
                   label=r"true $\omega_0$ (constant)")
    ax.plot(t, fit1["omega_gp"], "C0-", lw=1.5, label=r"M1 fit: $\omega_{GP}(t)$")
    ax.axhline(fit2["omega_0_hat"], color="C3", ls=":", lw=1.5,
               label=fr"M2 fit: $\omega_0 = {fit2['omega_0_hat']:.2f}$")
    ax.set_xlabel("time (s)"); ax.set_ylabel(r"$\omega$ (rad/s)")
    ax.set_title("Rate estimates", fontsize=10)
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    ax.set_ylim(0, 15)

    # Row 2: principal angles -- local plane vs GLOBAL plane
    ax = fig.add_subplot(gs[2, 2*col:2*col+2])
    U_global = fit1["U_hat"]
    U_list = fit2["U_list"]
    angles = np.array([principal_angles(U_global, U_list[i])
                        for i in range(len(U_list))])
    ax.plot(fit2["centers"], angles[:, 0], "o-", ms=4, label=r"$\theta_1$")
    ax.plot(fit2["centers"], angles[:, 1], "^-", ms=4, label=r"$\theta_2$")
    ax.axhline(5, color="gray", ls="--", lw=0.8, alpha=0.6)
    ax.set_xlabel("window center (s)")
    ax.set_ylabel("principal angle (deg)")
    ax.set_title("Local vs global plane", fontsize=10)
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    ax.set_ylim(0, max(35, angles.max() * 1.1))

# Row 3: BIC bar chart + text summary
ax = fig.add_subplot(gs[3, :2])
labels = ["M1-data", "M2-data"]
bics1 = [results[k]["bic1"] for k in labels]
bics2 = [results[k]["bic2"] for k in labels]
# Show BIC relative to the winner for each dataset (dBIC, lower=better)
offset = [min(bics1[i], bics2[i]) for i in range(2)]
dBIC1 = [bics1[i] - offset[i] for i in range(2)]
dBIC2 = [bics2[i] - offset[i] for i in range(2)]
xpos = np.arange(2)
w = 0.35
b1 = ax.bar(xpos - w/2, dBIC1, w, label="Model 1 fit", color="C0")
b2 = ax.bar(xpos + w/2, dBIC2, w, label="Model 2 fit", color="C3")
ax.set_xticks(xpos); ax.set_xticklabels(labels)
ax.set_ylabel(r"$\Delta$BIC  (lower = better)")
ax.set_title("Model comparison: $\\Delta$BIC within each dataset")
ax.legend(loc="upper left", frameon=False)
for rect, v in list(zip(b1, dBIC1)) + list(zip(b2, dBIC2)):
    ax.text(rect.get_x() + rect.get_width()/2, rect.get_height(),
            f"{v:.0f}", ha="center", va="bottom", fontsize=9)

# Summary text panel
ax = fig.add_subplot(gs[3, 2:])
ax.axis("off")
lines = ["Model comparison summary", "-" * 40]
for k in labels:
    R = results[k]
    winner = "M1" if R["bic1"] < R["bic2"] else "M2"
    dB = abs(R["bic1"] - R["bic2"])
    lines += [
        f"{k} (truth: {R['meta']['kind']}):",
        f"  resid sigma:  M1 = {np.sqrt(R['s2_1']):.3f}   "
        f"M2 = {np.sqrt(R['s2_2']):.3f}",
        f"  BIC winner:   {winner}   (|dBIC| = {dB:.0f})",
        "",
    ]
lines += [
    "Expected outcome:",
    "  - On M1-data, Model 1 wins (parsimony).",
    "  - On M2-data, Model 2 wins (Model 1's fixed-plane",
    "    assumption is violated, residuals grow).",
]
ax.text(0.0, 1.0, "\n".join(lines), family="monospace",
        fontsize=9, va="top", ha="left")

plt.savefig("/home/claude/model_comparison.png", dpi=140, bbox_inches="tight")
print(f"\nSaved figure to /home/claude/model_comparison.png")
