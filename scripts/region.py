"""Step 0b: allowed operating region. Solves the skid-pad drift equilibrium on a grid of
(drift angle, R) and marks where the steering angle and front-tire grip stay inside their limits.
Writes region.npz (grid data, reused by the slide figures) and figures/fig_region.*"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os, sys
sys.path.insert(0, os.getcwd())             # repository root, so the drift package is found
from drift.equilibria import skidpad_eq, limits

LOCK_DEG = 23.0                                   # steering lock of the P1 car

# Equilibrium grid: countersteer angle D (deg), front grip use FU, drive-force ratio FX, speed V.
betas = np.arange(8, 40.01, 0.25); Rs = np.arange(8, 25.01, 0.5)
D = np.full((len(Rs), len(betas)), np.nan); FU = D.copy(); FX = D.copy(); V = D.copy()
for i, R in enumerate(Rs):
    guess = None                                  # warm start from the previous grid point
    for j, b in enumerate(betas):
        ok, x, u = skidpad_eq(b, R, guess=guess)
        if ok and abs(u[0]) < np.pi/2:
            guess = (x[1], x[2], u[0], u[1]); L = limits(x, u)
            D[i, j] = -L['delta_deg']; FU[i, j] = L['front_use']; FX[i, j] = L['Fx_ratio']; V[i, j] = L['V']
        else:
            guess = None
np.savez('region.npz', betas=betas, Rs=Rs, D=D, FU=FU, FX=FX, V=V)


def beta_range(R, delta_max, front_max):
    """Range of drift angles (deg) at radius R inside the given steering and front-grip limits."""
    i = np.argmin(abs(Rs - R)); ok = (D[i] <= delta_max) & (FU[i] <= front_max)
    return (betas[ok].min(), betas[ok].max()) if ok.any() else None


for R in [10, 12, 14, 16, 20]:
    print(R, '80%lock/fu.90', beta_range(R, 0.8*LOCK_DEG, 0.90), 'lock/fu.95', beta_range(R, LOCK_DEG, 0.95),
          '80%/fu.95', beta_range(R, 0.8*LOCK_DEG, 0.95))

# Figure: allowed region (80% of steering lock, 90% front grip) with the limit contours.
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'mathtext.fontset': 'cm'})
fig, ax = plt.subplots(figsize=(3.5, 2.9))
B, RR = np.meshgrid(betas, Rs)
allowed = (D <= 0.8*LOCK_DEG) & (FU <= 0.90)
ax.contourf(B, RR, allowed.astype(float), levels=[0.5, 1.5], colors=['#cfe8d6'])
c1 = ax.contour(B, RR, D, levels=[0.8*LOCK_DEG, LOCK_DEG], colors=['#b5532b', '#7a2e14'], linestyles=['--', '-'], linewidths=0.9)
ax.clabel(c1, fmt={0.8*LOCK_DEG: 'steer 18.4°', LOCK_DEG: 'lock 23°'}, fontsize=5.5)
c2 = ax.contour(B, RR, FU, levels=[0.90, 0.95], colors=['#1f6f8b', '#0f3a4a'], linestyles=['--', '-'], linewidths=0.9)
ax.clabel(c2, fmt={0.90: 'front 90%', 0.95: 'front 95%'}, fontsize=5.5)
c3 = ax.contour(B, RR, V, levels=[7, 8, 9, 10, 11], colors='#888', linewidths=0.6, linestyles=':')
ax.clabel(c3, fmt=lambda v: f'{v:.0f} m/s', fontsize=5)
ax.plot(20.44, 14.23, 'k*', ms=7, label="Stanford test point")
ax.plot(23, 12, 'o', ms=4, color='#0072B2', label="design center (23°, 12 m)")
ax.set_xlabel('Drift angle |β| (deg)'); ax.set_ylabel('Circle radius R (m)')
ax.legend(loc='upper right', fontsize=5.5); ax.set_xlim(8, 40); ax.grid(alpha=.2)
os.makedirs('figures', exist_ok=True)
fig.tight_layout(pad=0.3); fig.savefig('figures/fig_region.pdf'); fig.savefig('figures/fig_region.png', dpi=300)
