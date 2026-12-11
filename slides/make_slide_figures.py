"""Slide-style plots for the presentation: white background, thick lines, labels of 18 pt or more at
the size they are placed on the slide, direct labels instead of legends. Everything is re-plotted from
results/, tables/ and the json files; the 3.5 in paper figures are not reused.

Run from the repo root after run_all.sh (and roa.py, stanford_true_state.py for their json files):
    python slides/make_slide_figures.py
Writes PNGs to slides/fig/. Each figure is made at the size (in inches) it has on the 13.33 x 7.5 in slide."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, os.getcwd())
OUT = "slides/fig"; os.makedirs(OUT, exist_ok=True)
INK, MUTED, GRID = "#1a1d23", "#5b6472", "#d9dde3"
COL = {"LQI": "#f25c1f", "Stanford": "#0e9ad0", "PID": "#dc9a00", "alt": "#8e5bd6", "ref": "#1a1d23"}
LS = {"LQI": "-", "Stanford": "--", "PID": "-."}
FS = 18
fam = "Carlito" if any(f.name == "Carlito" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({
    "font.family": fam, "font.size": FS, "axes.labelsize": FS, "legend.fontsize": FS, "xtick.labelsize": FS,
    "ytick.labelsize": FS, "axes.titlesize": FS, "lines.linewidth": 3.6, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.9, "legend.frameon": False, "savefig.dpi": 200, "axes.linewidth": 1.2,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED, "xtick.color": INK, "ytick.color": INK,
    "axes.facecolor": "white", "figure.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False,
    "mathtext.fontset": "dejavusans"})

dc = json.load(open("design_center.json"))
FR = json.load(open("results/frequency.json")); MU = json.load(open("results/mu_sweep.json"))
ROA = json.load(open("results/roa.json")); ES = json.load(open("results/eig_sweep.json"))
C3 = ["LQI", "Stanford", "PID"]


def R_(name):
    return np.load(f"results/{name}.npz")


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png"); plt.close(fig)


def ticks(ax, nx=5, ny=4):
    ax.xaxis.set_major_locator(MaxNLocator(nx)); ax.yaxis.set_major_locator(MaxNLocator(ny))


def tag(ax, x, y, s, color, **kw):
    """Direct label in data coordinates with a white halo so it stays readable over grid lines."""
    ax.text(x, y, s, color=color, fontsize=FS, fontweight="bold", va="center",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.85), **kw)


def path_radius(o):
    V = np.hypot(o["x"][:, 2], o["x"][:, 2] * o["x"][:, 0])
    return V / (o["x"][:, 1] + np.gradient(np.arctan(o["x"][:, 0]), o["t"]))


# ---- slide 5: allowed region --------------------------------------------------------------------------
z = np.load("region.npz"); B, RR = np.meshgrid(z["betas"], z["Rs"]); lock = 23.0
fig, ax = plt.subplots(figsize=(8.0, 4.7))
allowed = (z["D"] <= 0.8 * lock) & (z["FU"] <= 0.90)
ax.contourf(B, RR, allowed.astype(float), levels=[0.5, 1.5], colors=["#d8f0df"])
ax.contour(B, RR, z["D"], levels=[0.8 * lock], colors=[COL["LQI"]], linewidths=3)
ax.contour(B, RR, z["FU"], levels=[0.90], colors=[COL["Stanford"]], linewidths=3)
ax.plot(23, 12, "*", ms=30, color=INK, mec="white", mew=1.5, zorder=5)
ax.set_xlim(10, 36); ax.set_ylim(8, 22); ax.grid(False); ticks(ax, 6, 5)
ax.set_xlabel("drift angle (deg)"); ax.set_ylabel("radius R (m)")
ax.text(19.6, 19.3, "front grip\nunder 90%", color=COL["Stanford"], fontsize=FS, fontweight="bold", ha="right", va="center")
ax.text(26.3, 19.3, "80% of\nsteering lock", color=COL["LQI"], fontsize=FS, fontweight="bold", ha="left", va="center")
ax.text(22.6, 16.2, "allowed", color="#2e9e5b", fontsize=FS, fontweight="bold", ha="center", va="center")
ax.text(23, 10.1, "design point", color=INK, fontsize=FS, fontweight="bold", ha="center", va="center")
fig.tight_layout(pad=0.3); save(fig, "region")

# ---- slide 6: open loop trace --------------------------------------------------------------------------
from drift.design import load_dc
from drift.sim import simulate
d2 = load_dc()
fig, ax = plt.subplots(figsize=(5.2, 3.3))
for sgn, ls in ((1, "-"), (-1, "--")):
    o = simulate(lambda *a: d2["u_eq"], 6.0, lambda t: (d2["x_eq"][0], 12.0), d2, x0=d2["x_eq"] + sgn * np.array([0.002, 0, 0]))
    ax.plot(o["t"], -o["beta_deg"], ls, color=COL["LQI"])
ax.axhline(23, color=INK, lw=1.4)
ax.set_xlim(0, 3); ax.set_ylim(0, 50); ticks(ax, 3, 3); ax.set_xlabel("time (s)"); ax.set_ylabel("drift angle (deg)")
tag(ax, 0.2, 40, "0.1 deg more angle", COL["LQI"]); tag(ax, 0.2, 9, "0.1 deg less angle", COL["LQI"])
fig.tight_layout(pad=0.3); save(fig, "openloop")

# ---- slide 8: true against estimated drift angle (wrong initial estimate, noisy sensors) --------------------
fig, ax = plt.subplots(figsize=(6.6, 4.0))
o = R_("obs_main_fast_d_noise__LQI")
ax.plot(o["t"], -o["beta_deg"], color=INK, lw=2.6); ax.plot(o["t"], -o["betahat_deg"], color=COL["LQI"], ls="--")
ax.set_xlim(0, 1.5); ticks(ax, 4, 4); ax.set_xlabel("time (s)"); ax.set_ylabel("drift angle (deg)")
y0, y1 = ax.get_ylim()
tag(ax, 0.75, y0 + 0.72 * (y1 - y0), "true", INK); tag(ax, 0.75, y0 + 0.42 * (y1 - y0), "estimate", COL["LQI"])
fig.tight_layout(pad=0.3); save(fig, "estimate")

# ---- slide 10: tracking ----------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.0, 4.3))
o = R_("beta_step__LQI"); ax.plot(o["t"], -np.rad2deg(np.arctan(o["ref"][:, 0])), color=INK, lw=1.4)
for c in C3:
    o = R_(f"beta_step__{c}"); ax.plot(o["t"], -o["beta_deg"], color=COL[c], ls=LS[c])
ax.set_xlim(0, 6); ticks(ax, 6, 4); ax.set_xlabel("time (s)"); ax.set_ylabel("drift angle (deg)")
tag(ax, 2.5, 26.62, "LQI", COL["LQI"]); tag(ax, 2.0, 24.6, "Stanford", COL["Stanford"]); tag(ax, 0.25, 25.6, "PID", COL["PID"])
ax.set_ylim(22.7, 26.9); fig.tight_layout(pad=0.3); save(fig, "step_beta")

fig, ax = plt.subplots(figsize=(6.0, 4.3))
o = R_("R_step__LQI"); ax.plot(o["t"], o["ref"][:, 1], color=INK, lw=1.4)
RTOP = 15.5; peaks = []
for c in C3:
    o = R_(f"R_step__{c}"); pr = path_radius(o); peak = float(pr.max())
    ax.plot(o["t"], np.where(pr > RTOP, np.nan, pr), color=COL[c], ls=LS[c])       # line breaks where it leaves the axes
    if peak > RTOP: peaks.append(f"{c} {peak:.0f} m")
if peaks:
    tag(ax, 1.3, RTOP - 0.25, "peaks: " + ", ".join(peaks), INK)
ax.set_xlim(0, 6); ax.set_ylim(11.5, RTOP); ticks(ax, 6, 4); ax.set_xlabel("time (s)"); ax.set_ylabel("path radius (m)")
fig.tight_layout(pad=0.3); save(fig, "step_R")

# ---- slide 11: 800 N side force ---------------------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(9.0, 5.5), sharex=True)
for c in C3:
    o = R_(f"side_force__{c}"); t = o["t"]; kw = dict(color=COL[c], ls=LS[c])
    ax[0, 0].plot(t, -o["beta_deg"], **kw); ax[0, 1].plot(t, o["R"], **kw)
    ax[1, 0].plot(t, np.rad2deg(o["u"][:, 0]), **kw); ax[1, 1].plot(t, o["u"][:, 1] / 1000, **kw)
for a, lab in zip(ax.ravel(), ("drift angle (deg)", "radius (m)", "steering (deg)", "drive force (kN)")):
    a.set_ylabel(lab); ticks(a, 4, 3); a.set_xlim(0, 10)
ax[1, 0].set_xlabel("time (s)"); ax[1, 1].set_xlabel("time (s)")
tag(ax[0, 0], 5.2, 22.55, "LQI, PID", COL["LQI"]); tag(ax[0, 0], 5.2, 21.0, "Stanford", COL["Stanford"])
fig.align_ylabels(ax[:, 0]); fig.align_ylabels(ax[:, 1]); fig.tight_layout(pad=0.3, w_pad=1.2, h_pad=0.6); save(fig, "side_force")

# ---- results slide: drift angle under the 800 N side force ------------------------------------------------
fig, ax = plt.subplots(figsize=(5.2, 3.5))
ax.axhline(23, color=INK, lw=1.4)
for c in C3:
    o = R_(f"side_force__{c}"); ax.plot(o["t"], -o["beta_deg"], color=COL[c], ls=LS[c])
ax.set_xlim(0, 8); ax.set_ylim(20.2, 23.4); ticks(ax, 4, 3); ax.set_xlabel("time (s)"); ax.set_ylabel("drift angle (deg)")
tag(ax, 4.3, 22.55, "LQI, PID", COL["LQI"]); tag(ax, 4.3, 20.95, "Stanford", COL["Stanford"])
fig.tight_layout(pad=0.3); save(fig, "side_beta")

# ---- slide 12: robustness, three panels --------------------------------------------------------------------
PW, PH = 4.05, 4.0
fig, ax = plt.subplots(figsize=(PW, PH))
f = np.array(MU["factors"])
for c in C3:
    sb = np.array([MU["sweep"][c][str(x)]["ss_beta"] for x in f]); ax.plot(100 * f, -sb, color=COL[c], ls=LS[c])
ax.axvline(100, color=MUTED, lw=1.2, ls=":"); ax.set_ylim(-20, 30); ax.set_xlim(50, 150); ticks(ax, 3, 4)
ax.set_xlabel("friction (% of design)"); ax.set_ylabel("final angle error (deg)")
fig.tight_layout(pad=0.3); save(fig, "rob_mu")

fig, ax = plt.subplots(figsize=(PW, PH))
b, r = np.array(ROA["beta_deg"]), np.array(ROA["r"]); G = np.array(ROA["grid"]["Stanford"])
ax.pcolormesh(b, r, np.ones_like(G), cmap=ListedColormap(["#fde3d6"]), shading="nearest")
ax.pcolormesh(b, r, np.ma.masked_where(G < 0.5, G), cmap=ListedColormap([COL["Stanford"]]), shading="nearest", alpha=0.75)
ax.plot(23, dc["x_eq"][1], "*", ms=22, color=INK, mec="white", mew=1.2)
ax.text(15, 1.0, "returns", color="white", fontsize=FS, fontweight="bold", ha="center", va="center")
ax.text(38.5, 1.0, "does not", color="#b3401a", fontsize=FS, fontweight="bold", ha="center", va="center")
ax.grid(False); ticks(ax, 4, 4); ax.set_xlabel("start angle (deg)"); ax.set_ylabel("start yaw rate (rad/s)")
fig.tight_layout(pad=0.3); save(fig, "rob_roa")

fig, ax = plt.subplots(figsize=(PW, PH))
w = np.array(FR["w"])
for c in C3:
    ax.semilogx(w, np.array(FR[c]["sigma_S"]), color=COL[c], ls=LS[c])
ax.axhline(1, color=MUTED, lw=1.2, ls=":"); ax.set_xlim(1e-1, 1e3); ax.set_ylim(0, 3.8)
ax.set_xticks([1e-1, 1e1, 1e3]); ax.yaxis.set_major_locator(MaxNLocator(4))
ax.set_xlabel("frequency (rad/s)"); ax.set_ylabel(r"largest $\sigma(S)$")
fig.tight_layout(pad=0.3); save(fig, "rob_sigma")

# ---- backup: eigenvalue sweep of the fixed LQI gains over the allowed region ---------------------------------
fig, ax = plt.subplots(figsize=(8.2, 5.2))
eb, eR = np.array(ES["betas"]), np.array(ES["Rs"]); Z = np.array(ES["lqi"], float); inside = np.array(ES["allowed"], float) == 1
pc = ax.pcolormesh(eb, eR, np.ma.masked_invalid(Z), cmap="RdYlGn_r", vmin=-1.2, vmax=0.4, shading="nearest")
ax.contour(eb, eR, np.nan_to_num(inside.astype(float)), levels=[0.5], colors=[INK], linewidths=3)
ax.plot(23, 12, "*", ms=26, color=INK, mec="white", mew=1.5)
cb = fig.colorbar(pc, ax=ax, pad=0.02); cb.set_label("slowest pole, real part (1/s)"); cb.locator = MaxNLocator(4); cb.update_ticks()
ax.grid(False); ticks(ax, 5, 5); ax.set_xlabel("drift angle (deg)"); ax.set_ylabel("radius R (m)")
fig.tight_layout(pad=0.3); save(fig, "eig_sweep")

# ---- backup: fast against slow observer poles under sensor noise ---------------------------------------------
fig, ax = plt.subplots(figsize=(8.2, 5.0))
for obs, col, ls in (("main_slow_d", COL["Stanford"], "--"), ("main_fast_d", COL["LQI"], "-")):
    o = R_(f"obs_{obs}_noise__LQI"); ax.plot(o["t"], o["beta_deg"] - o["betahat_deg"], color=col, ls=ls, lw=2.4)
ax.set_xlim(0, 3); ticks(ax, 6, 5); ax.set_xlabel("time (s)"); ax.set_ylabel("angle estimation error (deg)")
tag(ax, 0.9, 1.6, "fast poles (chosen)", COL["LQI"]); tag(ax, 0.9, 1.1, "slow poles", COL["Stanford"])
fig.tight_layout(pad=0.3); save(fig, "obs_fast_slow")

# ---- backup: world-fixed wind --------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.6, 5.0))
o = R_("wind__LQI"); ax.plot(o["t"], -np.rad2deg(np.arctan(o["ref"][:, 0])), color=INK, lw=1.4)
for c in C3:
    o = R_(f"wind__{c}"); ax.plot(o["t"], -o["beta_deg"], color=COL[c], ls=LS[c], lw=3)
ax.set_xlim(0, 40); ticks(ax, 5, 5); ax.set_xlabel("time (s)"); ax.set_ylabel("drift angle (deg)")
fig.tight_layout(pad=0.3); save(fig, "wind")

# ---- backup: Stanford with the true state against Stanford with the observer --------------------------------
ST = json.load(open("results/stanford_true_state.json"))
fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.6), sharey=True)
for a, G, title in ((ax[0], np.array(ROA["grid"]["Stanford"]), "with observer"), (ax[1], np.array(ST["roa_true"], float), "with true state")):
    a.pcolormesh(b, r, np.ones_like(G), cmap=ListedColormap(["#eceff3"]), shading="nearest")
    a.pcolormesh(b, r, np.ma.masked_where(G < 0.5, G), cmap=ListedColormap([COL["Stanford"]]), shading="nearest", alpha=0.75)
    a.plot(23, dc["x_eq"][1], "*", ms=22, color=INK, mec="white", mew=1.2); a.grid(False); ticks(a, 4, 4)
    a.set_title(f"{title}: {int(G.sum())} of {G.size}"); a.set_xlabel("start angle (deg)")
ax[0].set_ylabel("start yaw rate (rad/s)"); fig.tight_layout(pad=0.3, w_pad=1.0); save(fig, "stanford_true")
print("figures written to", OUT)
