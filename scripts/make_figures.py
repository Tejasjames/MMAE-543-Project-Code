"""Step 5: figures (IEEE single column, 3.5 in wide, PDF and PNG) and tables from results/.
Run after linearize.py, design_controllers.py, design_pid.py, run_scenarios.py, robustness.py, frequency.py."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os, sys
sys.path.insert(0, os.getcwd())             # repository root, so the drift package is found
from drift.design import load_dc
from drift.sim import simulate

W1 = 3.5                                                   # IEEE single column width, in
plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm", "axes.labelsize": 8,
                     "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 1.1,
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.4, "legend.frameon": False,
                     "savefig.dpi": 300, "figure.dpi": 150, "axes.linewidth": 0.6})
STY = {"LQI": dict(color="#0072B2", ls="-"), "Stanford": dict(color="#D55E00", ls="--"),
       "PID": dict(color="#009E73", ls="-."), "LQI no integral": dict(color="#56B4E9", ls=":"),
       "LQI integral only": dict(color="#56B4E9", ls=":"), "LQI table ff": dict(color="#CC79A7", ls=":"),
       "ref": dict(color="k", ls="-", lw=0.6)}
os.makedirs("figures", exist_ok=True); os.makedirs("tables", exist_ok=True)
dc = load_dc(); g = json.load(open("gains.json"))
M = json.load(open("results/metrics.json"))["metrics"]
FR = json.load(open("results/frequency.json")); MU = json.load(open("results/mu_sweep.json"))


def R_(name):
    return np.load(f"results/{name}.npz")


def save(fig, name):
    fig.savefig(f"figures/{name}.pdf"); fig.savefig(f"figures/{name}.png"); plt.close(fig)


def four_panel(scn, ctrls, name, tmax=None, extra=None, ref=True, ylims=None):
    """Drift angle, radius, steering angle, drive force against time for several controllers."""
    fig, ax = plt.subplots(4, 1, figsize=(W1, 4.6), sharex=True)
    for i, c in enumerate(ctrls):
        o = R_(f"{scn}__{c}"); t = o["t"]; st = STY[c]
        if i == 0 and ref:
            ax[0].plot(t, -np.rad2deg(np.arctan(o["ref"][:, 0])), **STY["ref"], label="reference")
            ax[1].plot(t, o["ref"][:, 1], **STY["ref"])
        ax[0].plot(t, -o["beta_deg"], label=c, **st); ax[1].plot(t, o["R"], **st)
        ax[2].plot(t, np.rad2deg(o["u"][:, 0]), **st); ax[3].plot(t, o["u"][:, 1] / 1000, **st)
    ax[0].set_ylabel(r"drift angle $|\beta|$ (deg)"); ax[1].set_ylabel(r"radius $R$ (m)")
    ax[2].set_ylabel(r"steer $\delta$ (deg)"); ax[3].set_ylabel(r"drive $F_{xR}$ (kN)"); ax[3].set_xlabel("time (s)")
    if tmax: ax[0].set_xlim(0, tmax)
    if ylims:
        for a, yl in zip(ax, ylims):
            if yl: a.set_ylim(*yl)
    ax[0].legend(ncol=2, loc="best", handlelength=2.2, columnspacing=1.0)
    fig.align_ylabels(ax); fig.tight_layout(pad=0.3, h_pad=0.25); save(fig, name)


# 1. open-loop instability on the nonlinear model (inputs frozen at u_eq, 0.1 deg initial offset)
fig, ax = plt.subplots(2, 1, figsize=(W1, 2.6), sharex=True)
for sgn, ls in ((1, "-"), (-1, "--")):
    o = simulate(lambda *a: dc["u_eq"], 6.0, lambda t: (dc["x_eq"][0], 12.0), dc, x0=dc["x_eq"] + sgn * np.array([0.002, 0, 0]))
    lab = "$+0.1^\\circ$ initial offset" if sgn > 0 else "$-0.1^\\circ$ initial offset"
    ax[0].plot(o["t"], -o["beta_deg"], ls, color="#0072B2", label=lab); ax[1].plot(o["t"], o["x"][:, 1], ls, color="#0072B2")
ax[0].axhline(23, **STY["ref"]); ax[1].axhline(dc["x_eq"][1], **STY["ref"])
ax[0].set_ylabel(r"$|\beta|$ (deg)"); ax[1].set_ylabel(r"yaw rate $r$ (rad/s)"); ax[1].set_xlabel("time (s)")
ax[0].set_ylim(0, 50); ax[1].set_ylim(0, 1.5); ax[0].set_xlim(0, 3.2); ax[0].legend(loc="upper left")
fig.align_ylabels(ax); fig.tight_layout(pad=0.3); save(fig, "fig_openloop")

# 2-6. time responses, three controllers, identical conditions
C3 = ["LQI", "Stanford", "PID"]
four_panel("hold", C3, "fig_hold", tmax=8)
four_panel("beta_step", C3 + ["LQI integral only"], "fig_beta_step", tmax=8)
four_panel("R_step", C3 + ["LQI integral only"], "fig_R_step", tmax=8)
four_panel("side_force", C3 + ["LQI no integral"], "fig_side_force", tmax=12)
four_panel("wind", C3, "fig_wind", tmax=40)
four_panel("multi_step", C3, "fig_multi_step", tmax=30)
four_panel("mu_minus20", C3, "fig_mu_minus20", tmax=25, ylims=[(15, 50), (0, 14), None, None])
four_panel("noise", C3, "fig_noise", tmax=12)

# 7. estimation error
fig, ax = plt.subplots(3, 1, figsize=(W1, 4.2))
for obs, lab, st in (("main_fast_d", "fast poles", dict(color="#0072B2", ls="-")), ("main_slow_d", "slow poles", dict(color="#D55E00", ls="--"))):
    o = R_(f"obs_{obs}_noise__LQI"); ax[0].plot(o["t"], o["beta_deg"] - o["betahat_deg"], lw=0.7, label=lab + ", with sensor noise", **st)
ax[0].set_xlim(0, 3); ax[0].set_ylabel(r"$\beta-\hat\beta$ (deg)"); ax[0].legend(); ax[0].set_title("(a) initial error and sensor noise", fontsize=7.5, loc="left", pad=2)
for scn, lab, st in (("plainobs_side_force__LQI", "no disturbance state", dict(color="#D55E00", ls="--")),
                     ("side_force__LQI", "with disturbance state", dict(color="#0072B2", ls="-")),
                     ("obs_gps_fast_side_force__LQI", "GPS set, no disturbance state", dict(color="#009E73", ls="-."))):
    o = R_(scn); ax[1].plot(o["t"], o["beta_deg"] - o["betahat_deg"], label=lab, **st)
ax[1].set_xlim(0, 10); ax[1].set_ylabel(r"$\beta-\hat\beta$ (deg)"); ax[1].legend(); ax[1].set_title("(b) 800 N side force from t = 1 s", fontsize=7.5, loc="left", pad=2)
for scn, lab, st in (("obs_main_fast_d_linear_beta_step__LQI", "linear observer", dict(color="#D55E00", ls="--")),
                     ("beta_step__LQI", "nonlinear copy", dict(color="#0072B2", ls="-"))):
    o = R_(scn); ax[2].plot(o["t"], o["beta_deg"] - o["betahat_deg"], label=lab, **st)
ax[2].set_xlim(0, 8); ax[2].set_ylabel(r"$\beta-\hat\beta$ (deg)"); ax[2].set_xlabel("time (s)"); ax[2].legend()
ax[2].set_title("(c) drift angle step 23 to 26 deg at t = 1 s", fontsize=7.5, loc="left", pad=2)
fig.align_ylabels(ax); fig.tight_layout(pad=0.3, h_pad=0.5); fig.subplots_adjust(left=0.16); save(fig, "fig_estimation")

# 8. friction sweep
fig, ax = plt.subplots(2, 1, figsize=(W1, 3.0), sharex=True)
f = np.array(MU["factors"])
for c in C3:
    sb = np.array([MU["sweep"][c][str(x)]["ss_beta"] for x in f]); sR = np.array([MU["sweep"][c][str(x)]["ss_R"] for x in f])
    ax[0].plot(100 * f, -sb, marker="o", ms=2.2, label=c, **STY[c]); ax[1].plot(100 * f, sR, marker="o", ms=2.2, **STY[c])
ax[0].set_ylabel(r"$|\beta|$ error (deg)"); ax[1].set_ylabel(r"$R$ error (m)"); ax[1].set_xlabel(r"true friction, % of design $\mu$ = 0.55")
ax[0].set_ylim(-20, 30); ax[1].set_ylim(-10, 6); ax[0].legend(ncol=3)
fig.align_ylabels(ax); fig.tight_layout(pad=0.3); save(fig, "fig_mu_sweep")

# 9. singular values of S and T at the plant input
fig, ax = plt.subplots(2, 1, figsize=(W1, 3.2), sharex=True)
w = np.array(FR["w"])
for name, st in (("LQI, full state", dict(color="#56B4E9", ls=":")), ("LQI", STY["LQI"]), ("Stanford", STY["Stanford"]), ("PID", STY["PID"])):
    lab = name if name != "LQI" else "LQI + observer"
    lab = lab if name in ("LQI", "LQI, full state") else name + " + observer"
    ax[0].semilogx(w, 20 * np.log10(FR[name]["sigma_S"]), label=lab, **st); ax[1].semilogx(w, 20 * np.log10(FR[name]["sigma_T"]), **st)
ax[0].set_title("inputs scaled by 5 deg (steering) and 1 kN (drive force)", fontsize=6.5, loc="left", pad=2)
ax[0].set_ylabel(r"$\bar\sigma(S)$ (dB)"); ax[1].set_ylabel(r"$\bar\sigma(T)$ (dB)"); ax[1].set_xlabel("frequency (rad/s)")
ax[0].set_ylim(-40, 20); ax[1].set_ylim(-60, 20); ax[0].set_xlim(1e-2, 1e3); ax[0].legend(ncol=2)
fig.align_ylabels(ax); fig.tight_layout(pad=0.3); save(fig, "fig_singular_values")

# 10. pole map
fig, ax = plt.subplots(figsize=(W1, 2.4))
ax.plot(dc["eig_A"], [0, 0, 0], "kx", ms=6, mew=1.2, label="open loop")
for name, mk in (("LQI", "o"), ("Stanford", "s"), ("PID", "^")):
    ev = np.array(FR[name]["eig"]); ax.plot(ev[:, 0], ev[:, 1], mk, ms=4, mfc="none", mew=0.9, color=STY[name]["color"], label=name + " + observer")
ax.axvline(0, color="k", lw=0.6); ax.set_xlim(-60, 5); ax.set_xlabel("real part (1/s)"); ax.set_ylabel("imaginary part (rad/s)"); ax.legend(loc="upper left")
fig.tight_layout(pad=0.3); save(fig, "fig_poles")

# 11. path on the skid pad (repeated steps, LQI)
fig, ax = plt.subplots(figsize=(W1, 3.3))
for c in C3:
    o = R_(f"multi_step__{c}"); ax.plot(o["XY"][:, 0], o["XY"][:, 1], lw=0.8, label=c, **{k: v for k, v in STY[c].items()})
ax.set_aspect("equal"); ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.legend(loc="center")
fig.tight_layout(pad=0.3); save(fig, "fig_path")

# ---- tables ---------------------------------------------------------------------------------------
def fmt(v, nd=2):
    return "--" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{nd}f}"


rows = [
    ("Slowest closed-loop pole (1/s)", lambda c: fmt(FR[c]["slowest"])),
    ("Angle step: 5\\% settling time (s)", lambda c: fmt(M[f"beta_step__{c}"]["ts_beta"])),
    ("Angle step: overshoot (\\%)", lambda c: fmt(M[f"beta_step__{c}"]["os_beta"], 1)),
    ("Angle step: IAE $\\beta$ (deg s)", lambda c: fmt(M[f"beta_step__{c}"]["iae_beta"])),
    ("Angle step: peak $R$ error (m)", lambda c: fmt(M[f"beta_step__{c}"]["max_R"])),
    ("Radius step: 5\\% settling time (s)", lambda c: fmt(M[f"R_step__{c}"]["ts_R"])),
    ("Radius step: overshoot (\\%)", lambda c: fmt(M[f"R_step__{c}"]["os_R"], 1)),
    ("Radius step: IAE $R$ (m s)", lambda c: fmt(M[f"R_step__{c}"]["iae_R"])),
    ("Radius step: path-radius settling time (s)", lambda c: fmt(M[f"R_step__{c}"]["ts_Rpath"])),
    ("Angle step: peak $|\\tilde\\delta|$ (deg)", lambda c: fmt(M[f"beta_step__{c}"]["peak_ddelta"])),
    ("Angle step: RMS $\\tilde\\delta$ (deg)", lambda c: fmt(M[f"beta_step__{c}"]["rms_delta"])),
    ("Angle step: peak $|\\tilde F_{xR}|$ (N)", lambda c: fmt(M[f"beta_step__{c}"]["peak_dFx"], 0)),
    ("Radius step: peak $|\\tilde\\delta|$ (deg)", lambda c: fmt(M[f"R_step__{c}"]["peak_ddelta"])),
    ("Radius step: RMS $\\tilde\\delta$ (deg)", lambda c: fmt(M[f"R_step__{c}"]["rms_delta"])),
    ("Radius step: peak $|\\tilde F_{xR}|$ (N)", lambda c: fmt(M[f"R_step__{c}"]["peak_dFx"], 0)),
    ("Radius step: RMS $\\tilde F_{xR}$ (N)", lambda c: fmt(M[f"R_step__{c}"]["rms_Fx"], 0)),
    ("Side force: peak $|\\tilde\\delta|$ (deg)", lambda c: fmt(M[f"side_force__{c}"]["peak_ddelta"])),
    ("Side force: RMS $\\tilde F_{xR}$ (N)", lambda c: fmt(M[f"side_force__{c}"]["rms_Fx"], 0)),
    ("Angle step: RMS $\\tilde F_{xR}$ (N)", lambda c: fmt(M[f"beta_step__{c}"]["rms_Fx"], 0)),
    ("Angle step: peak $F_{xR}$ (N)", lambda c: fmt(M[f"beta_step__{c}"]["peak_Fx"], 0)),
    ("Side force 800 N: final $\\beta$ error (deg)", lambda c: fmt(M[f"side_force__{c}"]["ss_beta"])),
    ("Side force 800 N: final $R$ error (m)", lambda c: fmt(M[f"side_force__{c}"]["ss_R"])),
    ("Wind 800 N: peak $\\beta$ error (deg)", lambda c: fmt(M[f"wind__{c}"]["max_beta"])),
    ("$\\mu$ $-20\\%$: final $\\beta$ error (deg)", lambda c: fmt(M[f"mu_minus20__{c}"]["ss_beta"])),
    ("$\\mu$ $+20\\%$: final $\\beta$ error (deg)", lambda c: fmt(M[f"mu_plus20__{c}"]["ss_beta"])),
    ("Mass $+10\\%$: final $\\beta$ error (deg)", lambda c: fmt(M[f"mass_plus10__{c}"]["ss_beta"])),
    ("Mass $+10\\%$: final $R$ error (m)", lambda c: fmt(M[f"mass_plus10__{c}"]["ss_R"])),
    ("Exact kinematics: final $\\beta$ error (deg)", lambda c: fmt(M[f"exact_kin__{c}"]["ss_beta"])),
    ("Sensor noise: RMS $\\beta-\\hat\\beta$ (deg)", lambda c: fmt(M[f"noise__{c}"]["est_rms"], 3)),
    ("Friction range held within 3 deg and 1 m (\\% of design)", lambda c: "%.0f--%.0f" % (100 * MU["sweep"][c]["range"][0], 100 * MU["sweep"][c]["range"][1])),
    ("Peak $\\bar\\sigma(S)$", lambda c: fmt(FR[c]["S_peak"])),
    ("Peak $\\bar\\sigma(T)$", lambda c: fmt(FR[c]["T_peak"])),
    ("Phase margin, $\\delta$ loop (deg)", lambda c: fmt(FR[c]["margins_delta"]["phase_deg"], 1)),
    ("Phase margin, $F_{xR}$ loop (deg)", lambda c: fmt(FR[c]["margins_FxR"]["phase_deg"], 1)),
]
with open("tables/comparison.tex", "w") as fh, open("tables/comparison.csv", "w") as fc:
    fh.write("% Generated by scripts/make_figures.py. All runs: nonlinear model, same observer (main set, fast poles,\n% disturbance state), same initial state, references, disturbances and actuator limits.\n")
    fh.write("\\begin{tabular}{lccc}\n\\hline\nMetric & LQI & Stanford & PID \\\\\n\\hline\n")
    fc.write("metric,LQI,Stanford,PID\n")
    for lab, fn in rows:
        vals = [fn(c) for c in C3]
        fh.write(f"{lab} & " + " & ".join(vals) + " \\\\\n")
        fc.write('"' + lab.replace("\\hat\\beta", " betahat").replace("\\beta-", "beta -").replace("\\%", "%").replace("$", "").replace("\\", "") + '",' + ",".join(v.replace("--", "-") if v != "--" else "" for v in vals) + "\n")
    fh.write("\\hline\n\\end{tabular}\n")
print(open("tables/comparison.csv").read())


def small_table(name, header, runs, cols):
    """runs = [(row label, results key)], cols = [(column label, metric key, decimals)]."""
    with open(f"tables/{name}.csv", "w") as fc, open(f"tables/{name}.tex", "w") as fh:
        fc.write(header + "," + ",".join(c[0] for c in cols) + "\n")
        fh.write("% Generated by scripts/make_figures.py\n\\begin{tabular}{l" + "c" * len(cols) + "}\n\\hline\n" + header + " & " + " & ".join(c[0] for c in cols) + " \\\\\n\\hline\n")
        for lab, key in runs:
            vals = [fmt(M[key].get(k, float("nan")), nd) for _, k, nd in cols]
            fc.write(lab + "," + ",".join(vals) + "\n"); fh.write(lab + " & " + " & ".join(vals) + " \\\\\n")
        fh.write("\\hline\n\\end{tabular}\n")
    print(open(f"tables/{name}.csv").read())


STEP = [("settling s", "ts_beta", 2), ("overshoot %", "os_beta", 1), ("IAE beta deg s", "iae_beta", 2), ("peak R error m", "max_R", 2), ("peak FxR N", "peak_Fx", 0)]
SIDE = [("final beta error deg", "ss_beta", 2), ("final R error m", "ss_R", 2), ("peak beta error deg", "max_beta", 2)]
small_table("lqi_variants_angle_step", "controller", [(n, f"beta_step__{k}") for n, k in (
    ("LQI with reference feedforward (main)", "LQI"), ("LQI integral only", "LQI integral only"), ("LQI table feedforward", "LQI table ff"),
    ("Pole placement", "Pole placement"), ("Plain LQR", "LQR"), ("PID pairing A", "PID A"), ("PID pairing B (main PID)", "PID B"),
    ("PID static decoupler", "PID D"), ("Stanford", "Stanford"))], STEP)
small_table("side_force", "controller", [(n, f"side_force__{k}") for n, k in (
    ("LQI", "LQI"), ("LQI without integral", "LQI no integral"), ("Pole placement", "Pole placement"), ("Plain LQR", "LQR"),
    ("PID pairing A", "PID A"), ("PID pairing B", "PID B"), ("PID static decoupler", "PID D"), ("Stanford", "Stanford"))]
    + [("LQI full state", "full_state_side_force__LQI"), ("LQI observer without disturbance state", "plainobs_side_force__LQI"),
       ("LQI GPS set", "obs_gps_fast_side_force__LQI")], SIDE)
small_table("observers", "observer (LQI in the loop)", [(n, f"obs_{k}__LQI") for n, k in (
    ("main fast + disturbance state / noise", "main_fast_d_noise"), ("main slow + disturbance state / noise", "main_slow_d_noise"),
    ("main fast / noise", "main_fast_noise"), ("main slow / noise", "main_slow_noise"),
    ("GPS fast / noise", "gps_fast_noise"), ("GPS slow / noise", "gps_slow_noise"),
    ("main fast + disturbance state / linear observer / angle step", "main_fast_d_linear_beta_step"),
    ("main fast / linear observer / angle step", "main_fast_linear_beta_step"))]
    + [("main fast + disturbance state / nonlinear copy / angle step", "beta_step__LQI")],
    [("RMS beta - betahat deg", "est_rms", 3), ("final beta - betahat deg", "est_ss", 3), ("IAE beta deg s", "iae_beta", 2), ("RMS steer deg", "rms_delta", 3)])


# control effort, every scenario, three controllers
SCN = [("hold", "Hold from offset"), ("beta_step", "Angle step 23-26 deg"), ("R_step", "Radius step 12-14 m"), ("multi_step", "Repeated steps"),
       ("side_force", "Side force 800 N"), ("wind", "Wind 800 N"), ("mu_minus20", "Friction -20%"), ("mu_plus20", "Friction +20%"),
       ("mass_minus10", "Mass -10%"), ("mass_plus10", "Mass +10%"), ("exact_kin", "Exact kinematics"), ("noise", "Sensor noise + angle step")]
with open("tables/control_effort.csv", "w") as fc, open("tables/control_effort.tex", "w") as fh:
    fc.write("scenario,controller,peak |delta| deg,peak delta deviation deg,RMS delta deviation deg,peak FxR N,peak FxR deviation N,RMS FxR deviation N,time saturated %\n")
    fh.write("% Generated by scripts/make_figures.py. Deviations are from the design-center inputs (delta -13.84 deg, FxR 2527 N).\n% Limits: |delta| <= 23 deg, 0 <= FxR <= 4923 N.\n")
    fh.write("\\begin{tabular}{llcccccc}\n\\hline\nScenario & Controller & peak $|\\delta|$ & peak $|\\tilde\\delta|$ & RMS $\\tilde\\delta$ & peak $F_{xR}$ & RMS $\\tilde F_{xR}$ & sat. \\\\\n & & (deg) & (deg) & (deg) & (N) & (N) & (\\%) \\\\\n\\hline\n")
    for key, lab in SCN:
        for c in C3:
            m = M[f"{key}__{c}"]
            fc.write(f"{lab},{c},{m['peak_delta']:.2f},{m['peak_ddelta']:.2f},{m['rms_delta']:.2f},{m['peak_Fx']:.0f},{m['peak_dFx']:.0f},{m['rms_Fx']:.0f},{m['sat_pct']:.1f}\n")
            fh.write(f"{lab if c == 'LQI' else ''} & {c} & {m['peak_delta']:.2f} & {m['peak_ddelta']:.2f} & {m['rms_delta']:.2f} & {m['peak_Fx']:.0f} & {m['rms_Fx']:.0f} & {m['sat_pct']:.1f} \\\\\n")
    fh.write("\\hline\n\\end{tabular}\n")
print(open("tables/control_effort.csv").read())

# LQI weight options
with open("tables/lqi_weights.csv", "w") as fc:
    fc.write("drive force weight (largest acceptable deviation),slowest pole 1/s,peak sigma(S) with observer,peak sigma(T) with observer,angle step settling s,angle step IAE beta deg s,angle step peak FxR N,time at drive limit %,side force peak beta error deg,friction -20% final beta error deg\n")
    for lab, fk, ck in (("1000 N", "LQI drive 1000 N", "LQI drive 1000 N"), ("500 N (main)", "LQI", "LQI"), ("300 N", "LQI drive 300 N", "LQI drive 300 N")):
        b = M[f"beta_step__{ck}"]
        fc.write(f"{lab},{FR[fk]['slowest']:.2f},{FR[fk]['S_peak']:.2f},{FR[fk]['T_peak']:.2f},{b['ts_beta']:.2f},{b['iae_beta']:.2f},{b['peak_Fx']:.0f},{b['sat_pct']:.1f},{M[f'side_force__{ck}']['max_beta']:.2f},{M[f'mu_minus20__{ck}']['ss_beta']:.2f}\n")
print(open("tables/lqi_weights.csv").read())
small_table("radius_step", "controller", [(n, f"R_step__{k}") for n, k in (("LQI", "LQI"), ("LQI integral only", "LQI integral only"), ("Stanford", "Stanford"), ("PID", "PID"))],
            [("R = V/r settling s", "ts_R", 2), ("path radius settling s", "ts_Rpath", 2), ("peak steer deviation deg", "peak_ddelta", 2), ("peak |steer| deg", "peak_delta", 2), ("peak FxR deviation N", "peak_dFx", 0), ("saturated %", "sat_pct", 1)])


def mat(Mx, nd=4):
    return " \\\\\n".join(" & ".join(f"{v:.{nd}g}" for v in r) for r in np.atleast_2d(Mx))


w_ = g["weights"][g["chosen"]["lqi"]]
with open("tables/matrices.tex", "w") as fh:
    fh.write("% Generated by scripts/make_figures.py: design-center matrices and gains, SI units.\n")
    for nm, Mx in (("A", dc["A"]), ("B", dc["B"]), ("C_r", dc["C_r"]), ("C_m", dc["C_m"]), ("D_m", dc["D_m"]), ("C_g", dc["C_g"]),
                   ("L", w_["L"]), ("L_I", w_["L_I"]), ("K", g["observer"]["main_fast"]["K"]), ("K_e", g["observer"]["main_fast_d"]["K"]),
                   ("N_x", g["N_x"]), ("N_u", g["N_u"])):
        fh.write(f"\\begin{{align}}\n{nm} &= \\begin{{bmatrix}}\n{mat(np.array(Mx))}\n\\end{{bmatrix}}\n\\end{{align}}\n")
print("figures:", sorted(os.listdir("figures")))
