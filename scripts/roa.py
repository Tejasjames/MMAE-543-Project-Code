"""Region of attraction on a grid of initial conditions (drift angle, yaw rate), Ux at its
equilibrium value, for the three controllers with the observer in the loop (observer starts at the
design center, so it does not know the initial error). Also a Lyapunov estimate for the LQI:
the largest level set of V = x_a' P x_a (z = 0, Ux = Ux_eq slice) on which V_dot < 0 along the
nonlinear closed loop with the true state. Writes results/roa.json and figures/fig_roa.*"""
import json, os
from multiprocessing import Pool
import numpy as np
import os, sys
sys.path.insert(0, os.getcwd())             # repository root, so the drift package is found
from drift.design import load_dc, lqi
from drift.model import f, radius
from drift.sim import u_limits
from drift.scenarios import make_law, MAIN_OBS, tb
from drift.sim import simulate, Observer

CTRL = ["LQI", "Stanford", "PID"]
BET = np.arange(3.0, 47.01, 2.0); RR = np.arange(0.15, 1.151, 0.05)
T_END = 8.0


def work(item):
    c, b, r = item
    dc = load_dc(); g = json.load(open("gains.json"))
    x0 = np.array([tb(b), r, dc["x_eq"][2]])
    o = simulate(make_law(c, dc, g), T_END, lambda t: (tb(23.0), 12.0), dc,
                 observer=Observer(dc, np.array(g["observer"][MAIN_OBS]["K"]), "main"), x0=x0, dt=2e-3, log_every=5)
    conv = bool(o["ok"] and abs(o["beta_deg"][-1] + 23.0) < 0.5 and abs(o["R"][-1] - 12.0) < 0.3
                and np.ptp(o["beta_deg"][-50:]) < 0.2)
    return c, b, r, conv, float(100 * o["sat"].mean())


if __name__ == "__main__":
    dc = load_dc(); g = json.load(open("gains.json"))
    import sys
    if "--plot" in sys.argv:                  # redraw from the saved grid without rerunning the simulations
        grid = {c: np.array(v) for c, v in json.load(open("results/roa.json"))["grid"].items()}
    else:
        with Pool() as pool:
            res = pool.map(work, [(c, float(b), float(r)) for c in CTRL for b in BET for r in RR], chunksize=8)
        grid = {c: np.zeros((len(RR), len(BET))) for c in CTRL}
        for c, b, r, conv, sat in res:
            grid[c][np.argmin(abs(RR - r)), np.argmin(abs(BET - b))] = conv
    print(f"Converged initial conditions on the {len(BET)} x {len(RR)} grid (drift angle 3-47 deg, yaw rate 0.15-1.15 rad/s, design point 23 deg, {dc['x_eq'][1]:.3f} rad/s):")
    for c in CTRL:
        G = grid[c]; jc = np.argmin(abs(BET - 23.0)); ic = np.argmin(abs(RR - dc["x_eq"][1]))
        row = BET[G[ic] > 0]; col = RR[G[:, jc] > 0]
        print(f"  {c:9s}: {int(G.sum()):3d} of {G.size} ({100*G.mean():.0f}%);  drift angle range at r_eq: {row.min():.0f} to {row.max():.0f} deg;  yaw rate range at 23 deg: {col.min():.2f} to {col.max():.2f} rad/s")

    # Lyapunov estimate (L25) for the LQI with the true state
    w = g["weights"][g["chosen"]["lqi"]]
    LI, L, P, _ = lqi(dc["A"], dc["B"], dc["C_r"], np.diag(w["Q_I"]), np.diag(w["Q_x"]), np.diag(w["Q_u"]))
    lo, hi = u_limits(); bb = np.linspace(3, 47, 177); rr = np.linspace(0.15, 1.15, 201)
    Vv = np.zeros((len(rr), len(bb))); Vd = np.zeros_like(Vv)
    for i, r in enumerate(rr):
        for j, b in enumerate(bb):
            x = np.array([tb(b), r, dc["x_eq"][2]]); xt = x - dc["x_eq"]
            u = np.clip(dc["u_eq"] + L @ xt, lo, hi)
            xa = np.r_[0.0, 0.0, xt]
            xad = np.r_[x[0] - dc["x_eq"][0], radius(x) - 12.0, f(x, u)]
            Vv[i, j] = xa @ P @ xa; Vd[i, j] = 2 * xa @ P @ xad
    bad = (Vd >= 0) & (Vv > 1e-9)
    c_star = float(Vv[bad].min()) if bad.any() else float(Vv.max())
    ins = Vv < c_star
    print(f"Lyapunov level set V = x_a' P x_a < {c_star:.4f} (z = 0, Ux = Ux_eq): drift angle {bb[ins.any(axis=0)].min():.1f} to {bb[ins.any(axis=0)].max():.1f} deg, "
          f"yaw rate {rr[ins.any(axis=1)].min():.3f} to {rr[ins.any(axis=1)].max():.3f} rad/s")
    os.makedirs("results", exist_ok=True)
    json.dump(dict(beta_deg=BET.tolist(), r=RR.tolist(), grid={c: grid[c].tolist() for c in CTRL}, c_star=c_star), open("results/roa.json", "w"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm", "xtick.labelsize": 7, "ytick.labelsize": 7, "savefig.dpi": 300, "legend.fontsize": 6.5})
    fig, ax = plt.subplots(3, 1, figsize=(3.5, 5.2), sharex=True)
    col = {"LQI": "#0072B2", "Stanford": "#D55E00", "PID": "#009E73"}
    Bm, Rm = np.meshgrid(BET, RR)
    for a, c in zip(ax, CTRL):
        G = grid[c] > 0
        a.scatter(Bm[G], Rm[G], s=7, color=col[c], marker="s", label="converges")
        a.scatter(Bm[~G], Rm[~G], s=5, color="0.75", marker="x", linewidths=0.6, label="does not")
        if c == "LQI":
            a.contour(bb, rr, Vv, levels=[c_star], colors="k", linewidths=1.0)
            a.plot([], [], "k-", lw=1.0, label="Lyapunov level set")
        a.plot(23, dc["x_eq"][1], "k*", ms=7); a.set_ylabel("initial $r$ (rad/s)")
        a.set_title(f"({'abc'[CTRL.index(c)]}) {c}", fontsize=7.5, loc="left", pad=2); a.set_ylim(0.1, 1.2)
        a.legend(loc="upper left", ncol=3, handletextpad=0.2, columnspacing=0.8, frameon=True, framealpha=0.9)
    ax[-1].set_xlabel(r"initial drift angle $|\beta|$ (deg)")
    fig.text(0.5, 0.004, r"2D slice: $U_x(0)=U_{x,eq}$, observer starts at the design center." "\n" "LQI and PID converge from every tested point:" "\n" "their boundary lies outside the grid.", ha="center", va="bottom", fontsize=6.5, linespacing=1.3)
    fig.tight_layout(pad=0.3, rect=(0, 0.07, 1, 1)); fig.savefig("figures/fig_roa.pdf"); fig.savefig("figures/fig_roa.png"); plt.close(fig)
