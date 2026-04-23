"""
Time-varying jPCA via phase demodulation with a GP prior on log-frequency.

Model:
    y(t) = A [cos phi(t), sin phi(t)]^T + noise
    dphi/dt = omega(t),   log omega(t) ~ GP(mu, k_theta)

Two-step inference:
    1. Recover phase phi_hat(t) from the 2D behavioral subspace via arctan2, unwrap.
    2. Fit a GP to log(dphi_hat/dt) to get a smooth posterior over omega(t).

Additional analysis:
    Principal subspace angles between local jPCA planes estimated in sliding
    time windows vs the global plane. If the rotation plane is truly fixed
    and only omega varies, the angles should stay small across all windows
    regardless of the frequency regime.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel

rng = np.random.default_rng(0)

# ---------------------------------------------------------------------------
# 1. Synthetic data: FM oscillation embedded in an N-neuron population
# ---------------------------------------------------------------------------
T = 2000
dt = 0.01
t = np.arange(T) * dt
N = 40

omega_true = 2.0 * np.pi * (1.0 + 0.8 * np.sin(2 * np.pi * t / t[-1]))
phi_true = np.cumsum(omega_true) * dt

x = np.stack([np.cos(phi_true), np.sin(phi_true)], axis=1)

A = rng.standard_normal((N, 2))
Y = x @ A.T + 0.3 * rng.standard_normal((T, N))

# ---------------------------------------------------------------------------
# 2. Recover the behavioral 2-plane (global)
# ---------------------------------------------------------------------------
Yc = Y - Y.mean(0)
U, S, Vt = np.linalg.svd(Yc, full_matrices=False)
V_global = Vt[:2].T
scores = Yc @ V_global

# ---------------------------------------------------------------------------
# 3. Phase estimate + unwrap + numerical derivative
# ---------------------------------------------------------------------------
phi_hat = np.unwrap(np.arctan2(scores[:, 1], scores[:, 0]))
if np.corrcoef(phi_hat, phi_true)[0, 1] < 0:
    phi_hat = -phi_hat

omega_hat = np.gradient(phi_hat, dt)
mask = omega_hat > 0.1
t_obs = t[mask]
log_omega_obs = np.log(omega_hat[mask])

# ---------------------------------------------------------------------------
# 4. GP on log omega
# ---------------------------------------------------------------------------
idx = rng.choice(len(t_obs), size=300, replace=False)
idx.sort()
t_fit = t_obs[idx][:, None]
y_fit = log_omega_obs[idx]

kernel = (ConstantKernel(1.0, (1e-2, 1e2))
          * Matern(length_scale=1.0, length_scale_bounds=(0.1, 10.0), nu=1.5)
          + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-3, 1.0)))
gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=3)
gp.fit(t_fit, y_fit)
log_omega_mean, log_omega_std = gp.predict(t[:, None], return_std=True)
omega_gp = np.exp(log_omega_mean)
omega_lo = np.exp(log_omega_mean - 2 * log_omega_std)
omega_hi = np.exp(log_omega_mean + 2 * log_omega_std)

print(f"Learned kernel: {gp.kernel_}")
print(f"Recovery correlation (omega_true vs omega_gp): "
      f"{np.corrcoef(omega_true, omega_gp)[0, 1]:.3f}")

# ---------------------------------------------------------------------------
# 5. Principal subspace angles: local jPCA plane (per window) vs global plane
# ---------------------------------------------------------------------------
def principal_angles(V1, V2):
    """Principal angles (degrees) between two N x K column-orthonormal bases."""
    Q1, _ = np.linalg.qr(V1)
    Q2, _ = np.linalg.qr(V2)
    s = np.linalg.svd(Q1.T @ Q2, compute_uv=False)
    s = np.clip(s, -1.0, 1.0)
    return np.degrees(np.arccos(s))

win = 200
step = 50
starts = np.arange(0, T - win, step)
angles = np.zeros((len(starts), 2))
win_omega = np.zeros(len(starts))
win_centers = np.zeros(len(starts))

for i, s0 in enumerate(starts):
    sl = slice(s0, s0 + win)
    Yw = Y[sl] - Y[sl].mean(0)
    _, _, Vtw = np.linalg.svd(Yw, full_matrices=False)
    angles[i] = principal_angles(V_global, Vtw[:2].T)
    win_omega[i] = omega_gp[sl].mean()
    win_centers[i] = t[sl].mean()

print(f"\nSubspace angles across {len(starts)} windows (2.0 s each):")
print(f"  theta_1: mean {angles[:,0].mean():.2f} deg, max {angles[:,0].max():.2f} deg")
print(f"  theta_2: mean {angles[:,1].mean():.2f} deg, max {angles[:,1].max():.2f} deg")
print(f"  correlation(max-angle, window-omega): "
      f"{np.corrcoef(angles.max(1), win_omega)[0,1]:+.3f}")

# ---------------------------------------------------------------------------
# 6. Plot
# ---------------------------------------------------------------------------
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
import matplotlib as mpl

fig = plt.figure(figsize=(12, 11))
gs = fig.add_gridspec(4, 3, height_ratios=[1, 1, 1.3, 1])

ax0 = fig.add_subplot(gs[0, :])
ax0.plot(t, scores[:, 0], lw=0.8, label="PC1")
ax0.plot(t, scores[:, 1], lw=0.8, label="PC2")
ax0.set_title("Behavioral 2-plane scores")
ax0.set_xlabel("time (s)"); ax0.legend(loc="upper right", frameon=False)

ax1 = fig.add_subplot(gs[1, :])
ax1.plot(t_obs, omega_hat[mask], ".", ms=2, alpha=0.3, color="gray",
         label="noisy $\\hat\\omega$ (numerical deriv)")
ax1.plot(t, omega_true, "k-", lw=2, label=r"true $\omega(t)$")
ax1.plot(t, omega_gp, "C0-", lw=2, label="GP posterior mean")
ax1.fill_between(t, omega_lo, omega_hi, color="C0", alpha=0.2,
                 label="GP $\\pm 2\\sigma$")
ax1.set_title(r"Time-varying frequency $\omega(t)$ recovered by GP on $\log\omega$")
ax1.set_xlabel("time (s)"); ax1.set_ylabel(r"$\omega$ (rad/s)")
ax1.legend(loc="upper right", frameon=False, ncol=2, fontsize=8)
ax1.set_ylim(0, omega_true.max() * 1.5)

pts = scores[:, :2].reshape(-1, 1, 2)
segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
norm = Normalize(vmin=omega_gp.min(), vmax=omega_gp.max())
cmap = mpl.colormaps["viridis"]

ax2 = fig.add_subplot(gs[2, 0])
lc = LineCollection(segs, cmap=cmap, norm=norm, linewidths=0.8, alpha=0.9)
lc.set_array(omega_gp[:-1])
ax2.add_collection(lc)
ax2.set_xlim(scores[:, 0].min() * 1.1, scores[:, 0].max() * 1.1)
ax2.set_ylim(scores[:, 1].min() * 1.1, scores[:, 1].max() * 1.1)
ax2.set_aspect("equal")
ax2.set_title("Full trajectory\n(color = inferred $\\omega$)")
ax2.set_xlabel("PC1"); ax2.set_ylabel("PC2")
cb = plt.colorbar(lc, ax=ax2, fraction=0.046, pad=0.04)
cb.set_label(r"$\omega$ (rad/s)")

ax3 = fig.add_subplot(gs[2, 1])
fast_mask = omega_gp >= np.quantile(omega_gp, 0.75)
ax3.plot(scores[:, 0], scores[:, 1], color="lightgray", lw=0.4, alpha=0.6)
ax3.plot(scores[fast_mask, 0], scores[fast_mask, 1], "C3.", ms=1.5, alpha=0.7)
ax3.set_xlim(ax2.get_xlim()); ax3.set_ylim(ax2.get_ylim())
ax3.set_aspect("equal")
ax3.set_title(f"Fast regime\n($\\omega \\geq$ {np.quantile(omega_gp, 0.75):.1f} rad/s)")
ax3.set_xlabel("PC1"); ax3.set_ylabel("PC2")

ax4 = fig.add_subplot(gs[2, 2])
slow_mask = omega_gp <= np.quantile(omega_gp, 0.25)
ax4.plot(scores[:, 0], scores[:, 1], color="lightgray", lw=0.4, alpha=0.6)
ax4.plot(scores[slow_mask, 0], scores[slow_mask, 1], "C0.", ms=1.5, alpha=0.7)
ax4.set_xlim(ax2.get_xlim()); ax4.set_ylim(ax2.get_ylim())
ax4.set_aspect("equal")
ax4.set_title(f"Slow regime\n($\\omega \\leq$ {np.quantile(omega_gp, 0.25):.1f} rad/s)")
ax4.set_xlabel("PC1"); ax4.set_ylabel("PC2")

ax5 = fig.add_subplot(gs[3, :2])
sc = ax5.scatter(win_centers, angles[:, 0], c=win_omega, cmap="viridis",
                 s=30, label=r"$\theta_1$", edgecolor="k", linewidth=0.3)
ax5.scatter(win_centers, angles[:, 1], c=win_omega, cmap="viridis",
            s=30, marker="^", label=r"$\theta_2$",
            edgecolor="k", linewidth=0.3)
ax5.axhline(5, color="gray", ls="--", lw=0.8, alpha=0.6,
            label="5$^\\circ$ reference")
ax5.set_xlabel("window center (s)")
ax5.set_ylabel("principal angle (deg)")
ax5.set_title("Principal angles: local jPCA plane vs global jPCA plane\n"
              "(small angles $\\Rightarrow$ rotation plane fixed, only $\\omega$ varies)")
ax5.legend(loc="upper left", frameon=False)
cb2 = plt.colorbar(sc, ax=ax5, fraction=0.03, pad=0.02)
cb2.set_label(r"window-mean $\omega$ (rad/s)")
ax5.set_ylim(0, max(15, angles.max() * 1.2))

ax6 = fig.add_subplot(gs[3, 2])
ax6.scatter(win_omega, angles.max(1), s=20, c=win_omega, cmap="viridis",
            edgecolor="k", linewidth=0.3)
ax6.set_xlabel(r"window-mean $\omega$ (rad/s)")
ax6.set_ylabel(r"max principal angle (deg)")
ax6.set_title("Angle vs regime")
ax6.set_ylim(0, max(15, angles.max() * 1.2))

plt.tight_layout()
plt.savefig("/home/claude/tvjpca_demo.png", dpi=140)
print("\nSaved figure to /home/claude/tvjpca_demo.png")
