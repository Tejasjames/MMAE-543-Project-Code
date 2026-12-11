"""Step 2: LQI (two weight options) and Luenberger observers (two pole options, both sensor sets).
Prints gains and closed-loop eigenvalues and writes gains.json."""
import json
import numpy as np
from scipy.linalg import solve_continuous_lyapunov
from scipy.signal import place_poles
import os, sys
sys.path.insert(0, os.getcwd())             # repository root, so the drift package is found
from drift.design import load_dc, lqi, observer_gain, closed_loop_output_feedback, feedforward_gains
from drift.sim import augment_disturbance

np.set_printoptions(precision=4, suppress=True, linewidth=150)
dc = load_dc(); A, B, Cr = dc["A"], dc["B"], dc["C_r"]
deg = np.pi / 180

# ---- LQI weights -------------------------------------------------------------------------
# Option 1: identity. Option 2: normalized by the largest acceptable deviation of each
# variable (Bryson's rule): beta 2 deg, r 0.1 rad/s, Ux 0.5 m/s, delta 5 deg, FxR 1000/500/300 N,
# integral of beta error 2 deg*s, integral of R error 0.5 m*s.
xmax = np.array([0.035, 0.1, 0.5]); umax = np.array([5 * deg, 1000.0]); zmax = np.array([0.035, 0.5])
WEIGHTS = {
    "identity": (np.eye(2), np.eye(3), np.eye(2)),
    # Normalized weights with three choices of the largest acceptable drive-force deviation.
    # 1000 N is fastest but touches the drive limit on a 3 deg step (which leaves the rear tire only
    # about 1000 N of sideways grip) and has the highest peak sensitivity with the observer in the
    # loop; 300 N has the lowest peak sensitivity and is slowest. 500 N is the main design.
    "drive 1000 N": (np.diag(1 / zmax**2), np.diag(1 / xmax**2), np.diag(1 / umax**2)),
    "drive 500 N": (np.diag(1 / zmax**2), np.diag(1 / xmax**2), np.diag(1 / np.array([5 * deg, 500.0])**2)),
    "drive 300 N": (np.diag(1 / zmax**2), np.diag(1 / xmax**2), np.diag(1 / np.array([5 * deg, 300.0])**2)),
}
out = {"weights": {}, "observer": {}}
for name, (QI, Qx, Qu) in WEIGHTS.items():
    LI, L, P, ev = lqi(A, B, Cr, QI, Qx, Qu)
    ev = np.sort_complex(ev)
    print(f"== LQI, {name} weights ==")
    print("Q_I diag", np.diag(QI), " Q_x diag", np.diag(Qx), " Q_u diag", np.diag(Qu))
    print("L_I =\n", LI, "\nL =\n", L)
    print("eig(A_a + B_a [L_I L]) =", ev)
    print("P positive definite:", bool(np.all(np.linalg.eigvalsh(P) > 0)),
          " slowest pole", ev.real.max(), "\n")
    out["weights"][name] = dict(Q_I=np.diag(QI).tolist(), Q_x=np.diag(Qx).tolist(), Q_u=np.diag(Qu).tolist(),
                                L_I=LI.tolist(), L=L.tolist(), eig=[[e.real, e.imag] for e in ev])
MAIN = "drive 500 N"
LI, L, _, ev_c = lqi(A, B, Cr, *WEIGHTS[MAIN])

# ---- Observers -----------------------------------------------------------------------------
# Sensor noise used to compare pole choices (1 kHz samples): r 0.005 rad/s, Ux 0.05 m/s,
# ay 0.1 m/s^2, R 0.1 m (as V = R r: 0.1*r_eq + R_eq*0.005 in quadrature, about 0.09 m/s).
DT = 1e-3
NOISE = {"main": np.array([0.005, 0.05, 0.1]), "gps": np.array([0.005, 0.05, 0.1])}
NOISE_V = np.hypot(0.1 * dc["x_eq"][1], 12.0 * 0.005)
POLES = {"slow": [-5.0, -6.0, -7.0], "fast": [-15.0, -18.0, -21.0]}
for sensor, C in (("main", dc["C_m"]), ("gps", dc["C_v"])):
    for pname, poles in POLES.items():
        K = observer_gain(A, C, poles)
        F = A + K @ C
        sd_y = NOISE[sensor] if sensor == "main" else np.r_[NOISE[sensor][:2], NOISE_V]
        V = np.diag(sd_y ** 2 * DT)                    # noise intensity
        Pe = solve_continuous_lyapunov(F, -K @ V @ K.T)         # steady-state error covariance
        sd = np.sqrt(np.diag(Pe))
        print(f"== Observer, {sensor} set, {pname} poles {poles} ==")
        print("K =\n", K)
        print("eig(A + K C) =", np.sort(np.linalg.eigvals(F).real),
              " noise-driven std of beta^ error: %.4f deg, r^: %.5f rad/s, Ux^: %.4f m/s"
              % (sd[0] / deg / (1 + dc["x_eq"][0] ** 2), sd[1], sd[2]))
        Acl = closed_loop_output_feedback(A, B, Cr, L, LI, C, K)
        ev = np.sort_complex(np.linalg.eigvals(Acl))
        print("output-feedback closed loop (8 states) eig =", ev, "\n")
        out["observer"][f"{sensor}_{pname}"] = dict(poles=poles, K=K.tolist())
# ---- Observer with a constant-disturbance state (main set) -----------------------------------
# State [x~, d], d = unknown lateral acceleration at the CG. Four poles, three outputs: the gain is
# not unique, scipy's robust pole placement picks it.
POLES_D = {"slow": [-5.0, -6.0, -7.0, -4.0], "fast": [-15.0, -18.0, -21.0, -10.0]}
Ae, Ce = augment_disturbance(A, dc["C_m"], dc["x_eq"][2], "main")
Ne = np.vstack([Ce @ np.linalg.matrix_power(Ae, k) for k in range(4)])
print("== Disturbance-augmented observer, main set ==")
print("rank N_e =", np.linalg.matrix_rank(Ne), "of 4")
for pname, poles in POLES_D.items():
    Ke = -place_poles(Ae.T, Ce.T, poles).gain_matrix.T
    print(pname, "poles", poles, "\nK_e =\n", Ke, "\neig(A_e + K_e C_e) =", np.sort(np.linalg.eigvals(Ae + Ke @ Ce).real))
    out["observer"][f"main_{pname}_d"] = dict(poles=poles, K=Ke.tolist())

Nx, Nu = feedforward_gains(A, B, Cr)
print("\n== Reference feedforward of the linear model ==\nN_x =\n", Nx, "\nN_u =\n", Nu)
out["N_x"], out["N_u"] = Nx.tolist(), Nu.tolist()
# ---- Alternatives to the LQI: plain LQR and pole placement -----------------------------------
from scipy.linalg import solve_continuous_are
from drift.design import augment
QI_, Qx_, Qu_ = WEIGHTS[MAIN]
P_lqr = solve_continuous_are(A, B, Qx_, Qu_)
L_lqr = -np.linalg.solve(Qu_, B.T @ P_lqr)
print("\n== Plain LQR (same Q_x, Q_u, no integral state) ==\nL =\n", L_lqr,
      "\neig(A + B L) =", np.sort_complex(np.linalg.eigvals(A + B @ L_lqr)))
Aa, Ba = augment(A, B, Cr)
PP_POLES = [-1.5, -2.0 + 2.0j, -2.0 - 2.0j, -5.0, -30.0]
La_pp = -place_poles(Aa, Ba, PP_POLES).gain_matrix
print("\n== Pole placement on (A_a, B_a), poles", PP_POLES, "==\nL_I =\n", La_pp[:, :2], "\nL =\n", La_pp[:, 2:],
      "\neig =", np.sort_complex(np.linalg.eigvals(Aa + Ba @ La_pp)))
out["alternatives"] = dict(lqr=dict(L=L_lqr.tolist(), eig=[[e.real, e.imag] for e in np.linalg.eigvals(A + B @ L_lqr)]),
                           pole_placement=dict(poles=[[complex(p).real, complex(p).imag] for p in PP_POLES],
                                               L_I=La_pp[:, :2].tolist(), L=La_pp[:, 2:].tolist()))
# PBH test for the augmented observer pair (A_e, C_e), production sensors (r, Ux, ay)
print("\n== Observability of the augmented system [x~, d] with (r, Ux, ay) ==")
print("rank N_e =", np.linalg.matrix_rank(Ne), "of 4, singular values", np.linalg.svd(Ne, compute_uv=False))
for s_ in np.linalg.eigvals(Ae):
    Mx = np.vstack([Ae - s_ * np.eye(4), Ce])
    print("  eigenvalue %8.4f: rank [A_e - sI; C_e] = %d, sigma_min = %.4f" % (s_.real, np.linalg.matrix_rank(Mx), np.linalg.svd(Mx, compute_uv=False)[-1]))
for nm, rows in (("r only", [0]), ("Ux only", [1]), ("ay only", [2]), ("r, Ux", [0, 1]), ("r, ay", [0, 2]), ("Ux, ay", [1, 2])):
    Nn = np.vstack([Ce[rows] @ np.linalg.matrix_power(Ae, k) for k in range(4)])
    print(f"  sensors {nm:8s}: rank {np.linalg.matrix_rank(Nn)}, sigma_min {np.linalg.svd(Nn, compute_uv=False)[-1]:.4f}")
out["chosen"] = dict(lqi=MAIN, observer="fast", pid="B")
out["noise_std"] = {k: v.tolist() for k, v in NOISE.items()}
json.dump(out, open("gains.json", "w"), indent=1)
