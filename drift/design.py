"""Linear design tools in Prof. Das's notation.

State feedback  u~ = L x~ + L_I z,  A_cl = A_a + B_a [L_I L]
Integral state  z_dot = y_r - ref           (L21)
LQR/LQI         J = int 1/2 (x_a' Q_a x_a + u' Q_u u) dt,  K_a = Q_u^-1 B_a' P,  [L_I L] = -K_a   (L27-29)
Observer        xhat~_dot = A xhat~ + B u~ + K (yhat~ - y~),  error matrix A + K C   (L20)
"""
import json
import numpy as np
from scipy.linalg import solve_continuous_are


def load_dc(path="design_center.json"):
    d = json.load(open(path))
    return {k: (np.array(v) if isinstance(v, list) else v) for k, v in d.items()}


def augment(A, B, Cr):
    n, m = B.shape; q = Cr.shape[0]
    Aa = np.block([[np.zeros((q, q)), Cr], [np.zeros((n, q)), A]])
    Ba = np.vstack([np.zeros((q, m)), B])
    return Aa, Ba


def lqi(A, B, Cr, QI, Qx, Qu):
    """Returns L_I, L, P, closed-loop eigenvalues of A_a + B_a [L_I L]."""
    Aa, Ba = augment(A, B, Cr)
    Qa = np.block([[QI, np.zeros((QI.shape[0], Qx.shape[0]))], [np.zeros((Qx.shape[0], QI.shape[0])), Qx]])
    P = solve_continuous_are(Aa, Ba, Qa, Qu)
    Ka = np.linalg.solve(Qu, Ba.T @ P)
    La = -Ka
    q = Cr.shape[0]
    return La[:, :q], La[:, q:], P, np.linalg.eigvals(Aa + Ba @ La)


def observer_gain(A, C, poles):
    """K such that A + K C = diag(poles). C is square and invertible for both sensor sets
    (three sensors, three states), so this K is unique and the error components decouple."""
    return (np.diag(poles) - A) @ np.linalg.inv(C)


def closed_loop_output_feedback(A, B, Cr, L, LI, C, K):
    """States [z, x~, e], e = xhat~ - x~, z_dot = C_r xhat~ - ref~. Block triangular (separation)."""
    n = A.shape[0]; q = Cr.shape[0]
    return np.block([
        [np.zeros((q, q)), Cr, Cr],
        [B @ LI, A + B @ L, B @ L],
        [np.zeros((n, q)), np.zeros((n, n)), A + K @ C]])


# ---- PID baseline (L22: e = ref - y, u~ = K_P e + K_I z + K_D e_dot, z_dot = e) ---------------
N_FILT = 50.0     # derivative filter corner, rad/s (derivative taken on the filtered output)


def pid_structures(A, B, Cr):
    """Input maps W for u~ = W * (two SISO PID outputs).
    A: delta <- beta loop, FxR <- R loop.  B: delta <- R loop, FxR <- beta loop.
    D: static decoupler W = G(0)^-1 with G(0) = -C_r A^-1 B."""
    G0 = -Cr @ np.linalg.solve(A, B)
    return {"A": np.eye(2), "B": np.array([[0.0, 1.0], [1.0, 0.0]]), "D": np.linalg.inv(G0)}, G0


def pid_closed_loop(A, B, Cr, W, Kp, Ki, Kd, N=N_FILT):
    """States [x~, z, w]; w = low-passed y_r. Returns A_cl and the map u~ = Ku [x~, z, w]."""
    Kp, Ki, Kd = np.diag(Kp), np.diag(Ki), np.diag(Kd)
    Ku = np.hstack([-W @ (Kp + N * Kd) @ Cr, W @ Ki, W @ (N * Kd)])
    Aol = np.block([[A, np.zeros((3, 4))],
                    [-Cr, np.zeros((2, 4))],
                    [N * Cr, np.zeros((2, 2)), -N * np.eye(2)]])
    Bol = np.vstack([B, np.zeros((4, 2))])
    return Aol + Bol @ Ku, Ku


def feedforward_gains(A, B, Cr):
    """Steady state of the linear model for a reference change: x~_ss = N_x ref~, u~_ss = N_u ref~,
    from [A B; C_r 0] [N_x; N_u] = [0; I]  (L21 reference tracking)."""
    n, m = B.shape; q = Cr.shape[0]
    M = np.block([[A, B], [Cr, np.zeros((q, m))]])
    N = np.linalg.solve(M, np.vstack([np.zeros((n, q)), np.eye(q)]))
    return N[:n], N[n:]
