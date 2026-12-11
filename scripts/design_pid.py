"""Step 3b: PID baseline. Three structures (pairing A, pairing B, static decoupler), each tuned the
same way on the design-center linear model:
  1. global search (differential evolution) for the gains that push the slowest closed-loop pole
     furthest left, inside fixed gain bounds;
  2. local refinement (Nelder-Mead) of the same quadratic cost the LQI minimizes (Q_I, Q_x, Q_u),
     averaged over initial deviations of the Bryson size.
Prints gains, closed-loop eigenvalues and cost, and adds the result to gains.json."""
import json
import numpy as np
from scipy.linalg import solve_continuous_lyapunov
from scipy.optimize import differential_evolution, minimize
import os, sys
sys.path.insert(0, os.getcwd())             # repository root, so the drift package is found
from drift.design import load_dc, pid_structures, pid_closed_loop, lqi

np.set_printoptions(precision=4, suppress=True, linewidth=150)
dc = load_dc(); A, B, Cr = dc["A"], dc["B"], dc["C_r"]
g = json.load(open("gains.json"))
w = g["weights"][g["chosen"]["lqi"]]
QI, Qx, Qu = np.diag(w["Q_I"]), np.diag(w["Q_x"]), np.diag(w["Q_u"])
xmax = 1 / np.sqrt(np.diag(Qx)); umax = 1 / np.sqrt(np.diag(Qu)); ymax = np.array([0.035, 0.5])
X0 = np.zeros((7, 7)); X0[:3, :3] = np.diag(xmax**2)
BOUND = 20.0      # bound on the normalized gains
structs, G0 = pid_structures(A, B, Cr)
print("G(0) = -C_r A^-1 B =\n", G0, "\nstatic decoupler W = G(0)^-1 =\n", structs["D"])
rga = G0 * np.linalg.inv(G0).T
print("relative gain array of G(0) =\n", rga, "\n")


def unpack(k, name):
    """Normalized gains k (6) -> physical K_P, K_I, K_D. Loop i output is scaled to its input."""
    if name == "D":      # decoupler output is in output units: scale by the output size
        s = ymax
    else:                # loop output goes straight to an actuator
        act = umax if name == "A" else umax[::-1]
        s = act
    return k[0:2] * s / ymax, k[2:4] * s / ymax, k[4:6] * s / ymax


def absc(k, name):
    Acl, _ = pid_closed_loop(A, B, Cr, structs[name], *unpack(k, name))
    return np.linalg.eigvals(Acl).real.max()


def cost(k, name):
    if np.abs(k).max() > BOUND:
        return 1e6
    Acl, Ku = pid_closed_loop(A, B, Cr, structs[name], *unpack(k, name))
    if np.linalg.eigvals(Acl).real.max() > -0.05:
        return 1e6
    Qbar = Ku.T @ Qu @ Ku
    Qbar[:3, :3] += Qx; Qbar[3:5, 3:5] += QI
    P = solve_continuous_lyapunov(Acl.T, -Qbar)
    return 0.5 * np.trace(P @ X0)


# LQI reference cost for the same initial deviations
LI, L, P_lqi, _ = lqi(A, B, Cr, QI, Qx, Qu)
J_lqi = 0.5 * np.trace(P_lqi[2:, 2:] @ np.diag(xmax**2))
print("LQI cost for the same initial deviations: %.4f\n" % J_lqi)

out = {}
for name in ("A", "B", "D"):
    de = differential_evolution(absc, [(-BOUND, BOUND)] * 6, args=(name,), seed=1, tol=1e-8,
                                maxiter=400, popsize=30, polish=True)
    k = de.x
    stable = de.fun < -0.05
    if stable:
        nm = minimize(cost, k, args=(name,), method="Nelder-Mead",
                      options=dict(maxiter=6000, xatol=1e-6, fatol=1e-9))
        if nm.fun < 1e6:
            k = nm.x
    Kp, Ki, Kd = unpack(k, name)
    Acl, _ = pid_closed_loop(A, B, Cr, structs[name], Kp, Ki, Kd)
    ev = np.sort_complex(np.linalg.eigvals(Acl))
    J = cost(k, name)
    print(f"== PID structure {name} ==  best slowest pole from search: {de.fun:.4f}")
    print("K_P =", Kp, " K_I =", Ki, " K_D =", Kd)
    print("closed-loop eig =", ev)
    print("stable:", bool(ev.real.max() < 0), " cost J = %.4f (LQI %.4f)\n" % (J, J_lqi))
    out[name] = dict(W=structs[name].tolist(), Kp=Kp.tolist(), Ki=Ki.tolist(), Kd=Kd.tolist(),
                     eig=[[e.real, e.imag] for e in ev], J=float(J), stable=bool(ev.real.max() < 0),
                     slowest_pole=float(ev.real.max()))
g["pid"] = out; g["chosen"]["pid"] = min((n for n in out if out[n]["stable"]), key=lambda n: out[n]["J"]); g["pid_N"] = 50.0; g["lqi_cost_same_ic"] = float(J_lqi)
json.dump(g, open("gains.json", "w"), indent=1)
