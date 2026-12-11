"""Eigenvalue sweep: the design-center gains (LQI, observer, PID) applied to the linearization at
every equilibrium on a (drift angle, R) grid. Shows how far one fixed LTI design stays stable.
Writes results/eig_sweep.json and figures/fig_eig_sweep.*"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os, sys
sys.path.insert(0, os.getcwd())             # repository root, so the drift package is found
from drift.model import jacobians
from drift.equilibria import skidpad_eq, limits
from drift.outputs import h_track, h_main, out_jacobians
from drift.design import load_dc, augment, pid_closed_loop
from drift.sim import augment_disturbance

dc = load_dc(); g = json.load(open("gains.json"))
w = g["weights"][g["chosen"]["lqi"]]; La = np.hstack([np.array(w["L_I"]), np.array(w["L"])])
Ke = np.array(g["observer"]["main_fast_d"]["K"]); p = g["pid"][g["chosen"]["pid"]]
betas = np.arange(14.0, 32.01, 0.5); Rs = np.arange(8.0, 20.01, 0.5)
Z = {k: np.full((len(Rs), len(betas)), np.nan) for k in ("lqi", "obs", "pid", "ol", "allowed")}
for i, R in enumerate(Rs):
    guess = None
    for j, b in enumerate(betas):
        ok, x, u = skidpad_eq(b, R, guess=guess)
        if not ok:
            guess = None; continue
        guess = (x[1], x[2], u[0], u[1])
        A, B = jacobians(x, u); Cr, _ = out_jacobians(h_track, x, u); Cm, _ = out_jacobians(h_main, x, u)
        Aa, Ba = augment(A, B, Cr)
        Z["lqi"][i, j] = np.linalg.eigvals(Aa + Ba @ La).real.max()
        Ae, Ce = augment_disturbance(A, Cm, x[2], "main")
        Z["obs"][i, j] = np.linalg.eigvals(Ae + Ke @ Ce).real.max()
        Z["pid"][i, j] = np.linalg.eigvals(pid_closed_loop(A, B, Cr, np.array(p["W"]), p["Kp"], p["Ki"], p["Kd"], g["pid_N"])[0]).real.max()
        Z["ol"][i, j] = np.linalg.eigvals(A).real.max()
        lim = limits(x, u)
        Z["allowed"][i, j] = float(abs(lim["delta_deg"]) <= 0.8 * 23.0 and lim["front_use"] <= 0.90)
inside = Z["allowed"] == 1
print("Slowest pole (largest real part) with the fixed design-center gains, 1/s")
print("%-22s %10s %10s %10s %10s" % ("", "design ctr", "best", "worst in", "worst on"))
print("%-22s %10s %10s %10s %10s" % ("", "", "allowed", "allowed", "whole grid"))
ic, jc = np.argmin(abs(Rs - 12.0)), np.argmin(abs(betas - 23.0))
for k, lab in (("ol", "open loop"), ("lqi", "LQI state feedback"), ("obs", "observer error"), ("pid", "PID")):
    print("%-22s %10.3f %10.3f %10.3f %10.3f" % (lab, Z[k][ic, jc], np.nanmin(Z[k][inside]), np.nanmax(Z[k][inside]), np.nanmax(Z[k])))
for k, lab in (("lqi", "LQI"), ("obs", "observer"), ("pid", "PID")):
    uns = np.argwhere(Z[k] >= 0)
    print(f"{lab}: unstable at {len(uns)} of {np.isfinite(Z[k]).sum()} grid points" + (
        "; nearest to the design center: " + ", ".join(f"({betas[j]:.1f} deg, {Rs[i]:.1f} m)" for i, j in uns[:6]) if len(uns) else ""))
print("\nAlong R = 12 m:\n drift angle   open loop   LQI      observer   PID     allowed")
for j, b in enumerate(betas):
    if b % 1 == 0:
        print("   %5.1f     %8.3f  %8.3f  %8.3f  %8.3f   %s" % (b, Z["ol"][ic, j], Z["lqi"][ic, j], Z["obs"][ic, j], Z["pid"][ic, j], "yes" if inside[ic, j] else "no"))
os.makedirs("results", exist_ok=True)
json.dump(dict(betas=betas.tolist(), Rs=Rs.tolist(), **{k: np.where(np.isfinite(v), v, None).tolist() for k, v in Z.items()}), open("results/eig_sweep.json", "w"))

plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm", "xtick.labelsize": 7, "ytick.labelsize": 7, "savefig.dpi": 300})
fig, ax = plt.subplots(2, 1, figsize=(3.5, 4.4), sharex=True)
Bm, Rm = np.meshgrid(betas, Rs)
for a, k, lab in ((ax[0], "lqi", "(a) LQI state feedback"), (ax[1], "pid", "(b) PID")):
    lev = np.linspace(-2.5, 0.5, 13)
    cf = a.contourf(Bm, Rm, np.clip(Z[k], -2.5, 0.5), levels=lev, cmap="RdYlBu_r", extend="both")
    a.contour(Bm, Rm, Z[k], levels=[0.0], colors="k", linewidths=1.2)
    a.contour(Bm, Rm, np.nan_to_num(Z["allowed"]), levels=[0.5], colors="k", linewidths=0.8, linestyles="--")
    a.plot(23, 12, "ko", ms=3); a.set_ylabel("radius $R$ (m)"); a.set_title(lab, fontsize=7.5, loc="left", pad=2)
    cb = fig.colorbar(cf, ax=a, pad=0.02, ticks=[-2.5, -2, -1.5, -1, -0.5, 0, 0.5]); cb.set_label("slowest pole (1/s)", fontsize=7); cb.ax.tick_params(labelsize=6)
ax[1].set_xlabel(r"drift angle $|\beta|$ (deg)")
fig.tight_layout(pad=0.3); os.makedirs("figures", exist_ok=True)
fig.savefig("figures/fig_eig_sweep.pdf"); fig.savefig("figures/fig_eig_sweep.png"); plt.close(fig)
