"""Linear loop models at the design center, loop broken at the plant input (see scripts/frequency.py)."""
import json
import numpy as np
from .design import load_dc, pid_closed_loop
from .sim import augment_disturbance
from .controllers import Stanford
from .model import radius

dc = load_dc(); g = json.load(open("gains.json"))
A, B, Cr, Cm, Dm = dc["A"], dc["B"], dc["C_r"], dc["C_m"], dc["D_m"]
w_ = g["weights"][g["chosen"]["lqi"]]; L0, LI0 = np.array(w_["L"]), np.array(w_["L_I"])
Ke0 = np.array(g["observer"]["main_fast_d"]["K"])
Ae, Ce = augment_disturbance(A, Cm, dc["x_eq"][2], "main")
Be = np.vstack([B, np.zeros((1, 2))])
S3 = np.hstack([np.eye(3), np.zeros((3, 1))])         # picks xhat~ out of [xhat~, d]
U = np.diag([np.deg2rad(5.0), 1000.0])                  # input scaling (5 deg, 1 kN), as in Q_u
W = np.logspace(-2, 3, 1500)


def compensator(kind, L=None, LI=None, Ke=None):
    """Controller states xi_dot = Ac xi + By y, u = F xi. Returns Ac, By, F."""
    L = L0 if L is None else L; LI = LI0 if LI is None else LI; Ke = Ke0 if Ke is None else Ke
    if kind == "LQI":                                   # xi = [xhat_e (4), z (2)]
        F = np.hstack([L @ S3, LI]); extra = np.hstack([Cr @ S3, np.zeros((2, 2))])
    elif kind == "Stanford":                            # static law linearized numerically
        law = Stanford(); ref = (dc["x_eq"][0], radius(dc["x_eq"])); Ks = np.zeros((2, 3))
        for i in range(3):
            dx = np.zeros(3); dx[i] = 1e-6
            Ks[:, i] = (law(0, dc["x_eq"] + dx, ref, 0, False) - law(0, dc["x_eq"] - dx, ref, 0, False)) / 2e-6
        F = Ks @ S3; extra = np.zeros((0, 4))
    elif kind == "PID":                                 # xi = [xhat_e (4), z (2), w (2)]
        p = g["pid"][g["chosen"]["pid"]]; N = g["pid_N"]
        _, Ku = pid_closed_loop(A, B, Cr, np.array(p["W"]), p["Kp"], p["Ki"], p["Kd"], N)
        F = np.hstack([Ku[:, :3] @ S3, Ku[:, 3:]])
        extra = np.block([[-Cr @ S3, np.zeros((2, 4))], [N * Cr @ S3, np.zeros((2, 2)), -N * np.eye(2)]])
    nx = F.shape[1]
    obs = np.hstack([Ae + Ke @ Ce, np.zeros((4, nx - 4))]) + (Be + Ke @ Dm) @ F
    Ac = np.vstack([obs, extra]) if extra.shape[0] else obs
    By = np.vstack([-Ke, np.zeros((nx - 4, 3))])
    return Ac, By, F


def loop(kind, full_state=False, L=None, LI=None, Ke=None):
    """Open loop from plant input to controller output: (A_ol, B_ol, C_ol), u_out = C_ol x_ol."""
    L = L0 if L is None else L; LI = LI0 if LI is None else LI
    if full_state:                                      # LQI with the true state: xi = z
        Aol = np.block([[A, np.zeros((3, 2))], [Cr, np.zeros((2, 2))]])
        return Aol, np.vstack([B, np.zeros((2, 2))]), np.hstack([L, LI])
    Ac, By, F = compensator(kind, L, LI, Ke)
    n = Ac.shape[0]
    # y = Cm x + Dm u_in. The observer inside Ac uses its own command u = F xi as its input, so the
    # plant input reaches the controller only through the measured outputs.
    Aol = np.block([[A, np.zeros((3, n))], [By @ Cm, Ac]])
    Bol = np.vstack([B, By @ Dm])
    return Aol, Bol, np.hstack([np.zeros((2, 3)), F])




def sensitivity(Aol, Bol, Col, w=W):
    """sigma_max of S and T over frequency, and the loop-at-a-time scalar loops."""
    n = Aol.shape[0]; sS, sT, l1, l2 = [], [], [], []
    for wi in w:
        Lw = -np.linalg.solve(U, Col @ np.linalg.solve(1j * wi * np.eye(n) - Aol, Bol) @ U)
        S = np.linalg.inv(np.eye(2) + Lw); T = np.eye(2) - S
        sS.append(np.linalg.svd(S, compute_uv=False)[0]); sT.append(np.linalg.svd(T, compute_uv=False)[0])
        l1.append(1 / S[0, 0] - 1); l2.append(1 / S[1, 1] - 1)
    return np.array(sS), np.array(sT), np.array(l1), np.array(l2)
