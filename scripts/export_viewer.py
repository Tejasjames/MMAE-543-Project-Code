"""Exports everything a browser simulation needs into viewer_data.json: vehicle parameters, design
center, gains (LQI, feedforward, observer, PID, Stanford), limits, an equilibrium table over
(drift angle, R) for the Stanford law and the dials, and one reference trajectory (LQI, angle step)
to check a browser integration against Python."""
import json
import numpy as np
import os, sys
sys.path.insert(0, os.getcwd())             # repository root, so the drift package is found
from drift.model import P1
from drift.design import load_dc
from drift.equilibria import skidpad_eq, limits
from drift.sim import u_limits, DELTA_MAX
from drift.scenarios import NOISE_STD, MAIN_OBS

dc = load_dc(); g = json.load(open("gains.json"))
betas = np.arange(16.0, 30.01, 0.5); Rs = np.arange(8.0, 20.01, 0.5)
table = []
for R in Rs:
    guess = None; row = []
    for b in betas:
        ok, x, u = skidpad_eq(b, R, guess=guess)
        if ok:
            guess = (x[1], x[2], u[0], u[1]); lim = limits(x, u)
            allowed = bool(abs(lim["delta_deg"]) <= 0.8 * 23.0 and lim["front_use"] <= 0.90)
            row.append([x[0], x[1], x[2], u[0], u[1], allowed])
        else:
            guess = None; row.append(None)
    table.append(row)
o = np.load("results/beta_step__LQI.npz")
k = slice(None, None, 10)                                # 0.1 s samples
lo, hi = u_limits()
w = g["weights"][g["chosen"]["lqi"]]; p = g["pid"][g["chosen"]["pid"]]
out = dict(
    units="SI: rad, rad/s, m/s, m, N, s. beta is the state Uy/Ux; drift angle = atan(beta).",
    params=P1, dt=1e-3,
    limits=dict(delta_max=DELTA_MAX, FxR_min=float(lo[1]), FxR_max=float(hi[1])),
    design_center=dict(beta_deg=23.0, R=12.0, x_eq=dc["x_eq"].tolist(), u_eq=dc["u_eq"].tolist(),
                       A=dc["A"].tolist(), B=dc["B"].tolist(), C_r=dc["C_r"].tolist(), C_m=dc["C_m"].tolist(), D_m=dc["D_m"].tolist()),
    lqi=dict(L=w["L"], L_I=w["L_I"], N_x=g["N_x"], N_u=g["N_u"],
             law="u = u_eq + L (xhat - x_eq - N_x dref) + N_u dref + L_I z; z_dot = [betahat - beta_ref, Rhat - R_ref]; dref = ref - [beta_eq, R_eq]; z frozen while an input is saturated"),
    observer=dict(name=MAIN_OBS, K=g["observer"][MAIN_OBS]["K"], poles=g["observer"][MAIN_OBS]["poles"],
                  law="state [beta, r, Ux, d]; xhat_dot = f(xhat, u, side force m*d) + K[:3] (yhat - y); d_dot = K[3] (yhat - y); y = [r, Ux, ay]"),
    pid=dict(W=p["W"], Kp=p["Kp"], Ki=p["Ki"], Kd=p["Kd"], N=g["pid_N"],
             law="e = ref - [betahat, Rhat]; z_dot = e; w_dot = N (y - w); d = -N (y - w); u = u_eq + W (Kp e + Ki z + Kd d)"),
    stanford=dict(K_beta=2.0, K_r=4.0, K_Ux=0.423, source="Hindiyeh 2013, eqs. 4.29-4.37, Table 5.1"),
    noise_std=dict(r=NOISE_STD[0], Ux=NOISE_STD[1], ay=NOISE_STD[2]),
    equilibrium_table=dict(beta_deg=betas.tolist(), R=Rs.tolist(), columns=["beta", "r", "Ux", "delta", "FxR", "allowed"], rows_by_R=table),
    check=dict(scenario="LQI, observer in the loop, drift angle 23 -> 26 deg at t = 1 s, R = 12 m, start at x_eq, RK4 1 ms",
               t=o["t"][k].tolist(), beta=o["x"][k, 0].tolist(), r=o["x"][k, 1].tolist(), Ux=o["x"][k, 2].tolist(),
               delta=o["u"][k, 0].tolist(), FxR=o["u"][k, 1].tolist()))
json.dump(out, open("viewer_data.json", "w"))
print("viewer_data.json written:", len(json.dumps(out)) // 1024, "kB; equilibrium table", len(Rs), "x", len(betas))
