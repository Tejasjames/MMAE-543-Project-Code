"""Step 1: linearize at the design center (drift angle 23 deg, R = 12 m) and run the
open-loop analysis for both sensor sets. Prints everything and writes design_center.json.

Notation (Prof. Das): x~ = x - x_eq, u~ = u - u_eq, M = [B AB A^2B], N = [C; CA; CA^2].
"""
import json
import numpy as np
import os, sys
sys.path.insert(0, os.getcwd())             # repository root, so the drift package is found
from drift.model import P1, jacobians, speed, radius, beta_deg
from drift.equilibria import skidpad_eq, limits
from drift.outputs import h_track, h_main, h_gps, h_gpsv, out_jacobians

np.set_printoptions(precision=5, suppress=True, linewidth=140)
BETA_DEG, R_DES = 23.0, 12.0
rank = np.linalg.matrix_rank


def ctrb(A, B):
    return np.hstack([np.linalg.matrix_power(A, k) @ B for k in range(A.shape[0])])


def obsv(A, C):
    return np.vstack([C @ np.linalg.matrix_power(A, k) for k in range(A.shape[0])])


def pbh(A, B=None, C=None):
    """Rank of [A - sI, B] (or [A - sI; C]) at each eigenvalue s."""
    n = A.shape[0]; out = []
    for s in np.linalg.eigvals(A):
        Mx = np.hstack([A - s * np.eye(n), B]) if B is not None else np.vstack([A - s * np.eye(n), C])
        sv = np.linalg.svd(Mx, compute_uv=False)
        out.append((float(s.real), int(rank(Mx)), float(sv[n - 1])))
    return out


ok, x, u = skidpad_eq(BETA_DEG, R_DES)
assert ok
A, B = jacobians(x, u)
Cr, Dr = out_jacobians(h_track, x, u)
Cm, Dm = out_jacobians(h_main, x, u)
Cg, Dg = out_jacobians(h_gps, x, u)
Cv, Dv = out_jacobians(h_gpsv, x, u)
lim = limits(x, u)

print("== Equilibrium (design center) ==")
print("x_eq [beta, r, Ux] =", x, " drift angle deg =", beta_deg(x))
print("u_eq [delta, FxR]  =", u, " delta deg =", np.rad2deg(u[0]))
print("V =", speed(x), " R =", radius(x), " ay =", h_main(x, u)[2])
print("front grip used =", lim["front_use"], " FxR/(mu FzR) =", lim["Fx_ratio"],
      " front sat =", bool(lim["front_sat"]), " rear sat =", bool(lim["rear_sat"]))

print("\n== Linear model  x~dot = A x~ + B u~ ==")
print("A =\n", A); print("B =\n", B)
print("C_r (tracked [beta, R]) =\n", Cr, "\nD_r =\n", Dr)
print("C_m (main [r, Ux, ay]) =\n", Cm, "\nD_m =\n", Dm)
print("C_g (GPS [r, Ux, R]) =\n", Cg, "\nD_g =\n", Dg)
print("C_v (GPS as [r, Ux, V = R r]) =\n", Cv, "\nD_v =\n", Dv)

print("\n== Open-loop stability ==")
w, Vv = np.linalg.eig(A)
idx = np.argsort(w.real); w, Vv = w[idx], Vv[:, idx]
print("eig(A) =", w.real, " (imag max", np.abs(w.imag).max(), ")")
print("unstable:", int((w.real > 0).sum()), " time constants / doubling times (s):",
      [f"{(np.log(2) if s > 0 else 1) / abs(s):.3f}" for s in w.real])
print("eigenvectors (columns, unit norm, rows beta/r/Ux) =\n", Vv.real)

print("\n== Controllability ==")
M = ctrb(A, B)
print("rank M [B AB A2B] =", rank(M), " sigma(M) =", np.linalg.svd(M, compute_uv=False))
for name, j in (("delta only", 0), ("FxR only", 1)):
    print(f"rank M, {name} =", rank(ctrb(A, B[:, [j]])))
Bs = B * np.array([np.deg2rad(1.0), 1000.0])   # per 1 deg steer, per 1 kN drive
print("PBH [A-sI, B] per eigenvalue (s, rank, sigma_min; B scaled per deg / per kN):")
for s, rk, sm in pbh(A, B=Bs): print(f"  s={s:8.4f}  rank={rk}  sigma_min={sm:.4f}")
for name, j in (("delta only", 0), ("FxR only", 1)):
    print(f"  {name}:", [(round(s, 3), rk, round(sm, 4)) for s, rk, sm in pbh(A, B=Bs[:, [j]])])
Pi = np.block([[A, B], [Cr, Dr]])
print("integral-action condition: rank [A B; C_r 0] =", rank(Pi), "of 5,  det =", np.linalg.det(Pi))
Aa = np.block([[np.zeros((2, 2)), Cr], [np.zeros((3, 2)), A]]); Ba = np.vstack([Dr, B])
print("rank M_a for (A_a, B_a), z~dot = y_r~ :", rank(ctrb(Aa, Ba)), "of 5")
from scipy.linalg import eig as geig
zz = geig(Pi, np.diag([1, 1, 1, 0, 0]), right=False)
print("transmission zeros of (A, B, C_r):", zz[np.isfinite(zz)])
print("R estimate sensitivity: dR/dbeta =", Cr[1, 0], "m per unit beta =",
      Cr[1, 0] * np.deg2rad(1) * (1 + x[0]**2), "m per deg of drift angle")

print("\n== Observability ==")
sets = {"main [r, Ux, ay]": Cm, "GPS [r, Ux, R]": Cg, "GPS [r, Ux, V=R r]": Cv, "[r, Ux] only": Cm[:2],
        "[r] only": Cm[[0]], "[Ux] only": Cm[[1]], "[ay] only": Cm[[2]], "[R] only": Cg[[2]]}
for name, C in sets.items():
    N = obsv(A, C)
    print(f"{name:18s} rank N = {rank(N)}  sigma(N) = {np.linalg.svd(N, compute_uv=False)}")
    print("    PBH [A-sI; C]:", [(round(s, 3), rk, round(sm, 4)) for s, rk, sm in pbh(A, C=C)])

json.dump(dict(beta_deg=BETA_DEG, R=R_DES, x_eq=x.tolist(), u_eq=u.tolist(), A=A.tolist(), B=B.tolist(),
               C_r=Cr.tolist(), D_r=Dr.tolist(), C_m=Cm.tolist(), D_m=Dm.tolist(),
               C_g=Cg.tolist(), D_g=Dg.tolist(), eig_A=w.real.tolist(),
               C_v=Cv.tolist(), D_v=Dv.tolist(),
               y_eq_main=h_main(x, u).tolist(), y_eq_gps=h_gps(x, u).tolist(), y_eq_gpsv=h_gpsv(x, u).tolist()),
          open("design_center.json", "w"), indent=1)
