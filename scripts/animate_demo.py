"""Animated demo from saved runs: top view of the car on the skid pad with live plots.

    python scripts/animate_demo.py                         # repeated steps, LQI with Stanford as ghost car
    python scripts/animate_demo.py side_force LQI Stanford # any scenario and controllers from results/
    python scripts/animate_demo.py multi_step LQI PID --show   # play in a window instead of writing a file

Writes demo/<scenario>__<controller>_vs_<ghost>.mp4 (needs ffmpeg; falls back to .gif).
Run run_scenarios.py first."""
import os, sys
import numpy as np
import matplotlib
SHOW = "--show" in sys.argv
if not SHOW:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Polygon
from matplotlib.transforms import Affine2D
import os, sys
sys.path.insert(0, os.getcwd())             # repository root, so the drift package is found
from drift.model import P1

args = [a for a in sys.argv[1:] if not a.startswith("--")]
scn = args[0] if len(args) > 0 else "multi_step"
main = args[1] if len(args) > 1 else "LQI"
ghost = args[2] if len(args) > 2 else "Stanford"
A_, B_ = P1["a"], P1["b"]; HALF_W = 0.8
COL = {"LQI": "#0072B2", "Stanford": "#D55E00", "PID": "#009E73"}
FPS, STEP = 25, 4                                   # results are logged at 100 Hz

runs = {c: np.load(f"results/{scn}__{c}.npz") for c in (main, ghost)}
t = runs[main]["t"]; idx = np.arange(0, len(t), STEP)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25})
fig = plt.figure(figsize=(12.8, 7.2), facecolor="white")
gs = fig.add_gridspec(4, 2, width_ratios=[1.25, 1], left=0.04, right=0.98, top=0.93, bottom=0.08, hspace=0.35, wspace=0.12)
axm = fig.add_subplot(gs[:, 0]); axs = [fig.add_subplot(gs[i, 1]) for i in range(4)]
allxy = np.vstack([r["XY"] for r in runs.values()])
cx, cy = allxy.mean(axis=0); span = max(np.ptp(allxy[:, 0]), np.ptp(allxy[:, 1])) / 2 + 4
axm.set_xlim(cx - span, cx + span); axm.set_ylim(cy - span, cy + span); axm.set_aspect("equal")
axm.set_xlabel("X (m)"); axm.set_ylabel("Y (m)")
title = fig.suptitle("", fontsize=12)


def car_patches(color, alpha):
    body = Polygon([[-B_ - 0.5, -HALF_W], [A_ + 0.6, -HALF_W], [A_ + 0.9, 0], [A_ + 0.6, HALF_W], [-B_ - 0.5, HALF_W]],
                   closed=True, fc=color, ec="k", alpha=alpha, lw=0.8, zorder=5)
    wheels = [Polygon([[-0.33, -0.12], [0.33, -0.12], [0.33, 0.12], [-0.33, 0.12]], closed=True, fc="k", alpha=min(1, alpha + 0.3), zorder=6) for _ in range(4)]
    axm.add_patch(body); [axm.add_patch(w) for w in wheels]
    trail, = axm.plot([], [], color=color, lw=1.0, alpha=min(1, alpha + 0.2))
    vel, = axm.plot([], [], color="k", lw=1.2, alpha=alpha, zorder=7)
    return body, wheels, trail, vel


def place(parts, r, k):
    body, wheels, trail, vel = parts
    X, Y = r["XY"][k]; psi = r["psi"][k]; d = r["u"][k, 0]; beta = r["x"][k, 0]
    T = Affine2D().rotate(psi).translate(X, Y) + axm.transData
    body.set_transform(T)
    for w_, (lx, ly, st) in zip(wheels, ((A_, HALF_W, d), (A_, -HALF_W, d), (-B_, HALF_W, 0), (-B_, -HALF_W, 0))):
        w_.set_transform(Affine2D().rotate(st).translate(lx, ly) + T)
    k0 = max(0, k - 1500); trail.set_data(r["XY"][k0:k + 1, 0], r["XY"][k0:k + 1, 1])
    ang = psi + np.arctan(beta); vel.set_data([X, X + 3 * np.cos(ang)], [Y, Y + 3 * np.sin(ang)])


parts = {ghost: car_patches(COL.get(ghost, "gray"), 0.35), main: car_patches(COL.get(main, "C0"), 0.95)}
axm.plot([], [], color=COL.get(main, "C0"), lw=4, label=main); axm.plot([], [], color=COL.get(ghost, "gray"), lw=4, alpha=0.45, label=f"{ghost} (ghost)")
axm.plot([], [], color="k", lw=1.2, label="velocity direction"); axm.legend(loc="upper right", fontsize=8)
series = [(lambda r: -r["beta_deg"], lambda r: -np.rad2deg(np.arctan(r["ref"][:, 0])), "drift angle (deg)"),
          (lambda r: r["R"], lambda r: r["ref"][:, 1], "radius R (m)"),
          (lambda r: np.rad2deg(r["u"][:, 0]), None, "steer (deg)"),
          (lambda r: r["u"][:, 1] / 1000, None, "drive force (kN)")]
lines = []
for a, (fy, fr, lab) in zip(axs, series):
    ys = [fy(r) for r in runs.values()]
    if fr is not None:
        ref = fr(runs[main]); a.plot(t, ref, color="k", lw=0.8); ys.append(ref)
    lo, hi = min(np.percentile(y, 0.5) for y in ys), max(np.percentile(y, 99.5) for y in ys)
    pad = 0.15 * (hi - lo + 1e-6); a.set_ylim(lo - pad, hi + pad); a.set_xlim(0, t[-1]); a.set_ylabel(lab)
    lines.append({c: a.plot([], [], color=COL.get(c, "gray"), lw=1.4 if c == main else 1.0, alpha=1.0 if c == main else 0.6, ls="-" if c == main else "--")[0] for c in (ghost, main)})
axs[-1].set_xlabel("time (s)")
est, = axs[0].plot([], [], color=COL.get(main, "C0"), lw=0.8, ls=":", label="estimate")
axs[0].legend(loc="lower right", fontsize=7)


def update(i):
    k = idx[i]
    for c, r in runs.items():
        kk = min(k, len(r["t"]) - 1); place(parts[c], r, kk)
        for ln, (fy, _, _) in zip(lines, series):
            ln[c].set_data(r["t"][:kk + 1], fy(r)[:kk + 1])
    r = runs[main]; est.set_data(r["t"][:k + 1], -r["betahat_deg"][:k + 1])
    title.set_text(f"{scn.replace('_', ' ')}: {main} vs {ghost}     t = {t[k]:5.2f} s     "
                   f"drift {-r['beta_deg'][k]:5.2f} deg   R {r['R'][k]:5.2f} m   steer {np.rad2deg(r['u'][k, 0]):6.2f} deg   drive {r['u'][k, 1]:5.0f} N")
    return []


ani = animation.FuncAnimation(fig, update, frames=len(idx), interval=1000 / FPS, blit=False)
if SHOW:
    plt.show()
else:
    os.makedirs("demo", exist_ok=True)
    out = f"demo/{scn}__{main}_vs_{ghost}".replace(" ", "_")
    try:
        ani.save(out + ".mp4", writer=animation.FFMpegWriter(fps=FPS, bitrate=2500), dpi=100); print("wrote", out + ".mp4")
    except Exception as e:                           # no ffmpeg on this machine
        ani.save(out + ".gif", writer=animation.PillowWriter(fps=FPS), dpi=60); print("wrote", out + ".gif", "(", e, ")")
