"""Control laws. Each is a callable law(t, xhat, ref, dt, sat, R_meas) -> u = [delta, FxR].
ref = (beta_ref as the state beta = Uy/Ux, R_ref in m)."""
import numpy as np
from .model import P1, loads, radius
from .equilibria import skidpad_eq
from .design import feedforward_gains


class EqTable:
    """Equilibrium (x_eq, u_eq) for a reference (beta, R); cached, warm-started."""

    def __init__(self, p=P1):
        self.p, self.cache, self.last = p, {}, None

    def __call__(self, ref):
        key = (round(float(ref[0]), 9), round(float(ref[1]), 9))
        if key not in self.cache:
            bdeg = np.rad2deg(np.arctan(-ref[0]))
            ok, x, u = skidpad_eq(bdeg, ref[1], self.p, guess=self.last)
            if not ok:
                ok, x, u = skidpad_eq(bdeg, ref[1], self.p)
            assert ok, f"no equilibrium for {key}"
            self.cache[key] = (x, u); self.last = (x[1], x[2], u[0], u[1])
        return self.cache[key]


class LQI:
    """u = u_eq + L (xhat - x_eq) + L_I z,  z_dot = [beta - beta_ref, R - R_ref].
    feedforward=False   : x_eq, u_eq stay at the design center; only the integrator moves the car.
    feedforward="linear": u = u_eq + L (xhat - x_eq - N_x ref~) + N_u ref~ + L_I z, constant gains
                          N_x, N_u from the linear model (still one fixed LTI design).
    feedforward=True    : x_eq, u_eq follow the reference from the nonlinear equilibrium table.
    integral=False   : L_I z dropped (for the with/without-integral comparison)."""

    def __init__(self, dc, L, LI, feedforward=False, integral=True, antiwindup=True):
        self.dc, self.L, self.LI = dc, L, LI
        self.ff, self.integral, self.aw = feedforward, integral, antiwindup
        self.z = np.zeros(2); self.table = EqTable() if feedforward is True else None
        if feedforward == "linear":
            self.Nx, self.Nu = feedforward_gains(dc["A"], dc["B"], dc["C_r"])
            self.ref0 = np.array([dc["x_eq"][0], radius(dc["x_eq"])])

    def __call__(self, t, xhat, ref, dt, sat, R_meas=None):
        if self.ff is True:
            x_eq, u_eq = self.table(ref)
        else:
            x_eq, u_eq = self.dc["x_eq"], self.dc["u_eq"]
            if self.ff == "linear":
                dr = np.asarray(ref) - self.ref0
                x_eq, u_eq = x_eq + self.Nx @ dr, u_eq + self.Nu @ dr
        R = radius(xhat) if R_meas is None else R_meas
        e = np.array([xhat[0] - ref[0], R - ref[1]])
        if self.integral and not (self.aw and sat):
            self.z = self.z + dt * e
        return u_eq + self.L @ (xhat - x_eq) + (self.LI @ self.z if self.integral else 0.0)


class Stanford:
    """Successive-loop drift controller after Hindiyeh (2013), eqs. 4.29-4.37, pp. 109-112; gains from Table 5.1, p. 127.
    Outer loop:  r_des = r_eq + K_beta e_beta,          e_beta = beta - beta_eq
    Inner loop:  e_r = r - r_des, front lateral force chosen so that e_r_dot = -K_r e_r
    Speed loop:  FxR = FxR_eq - m K_Ux (Ux - Ux_eq)
    Mode 2:      if the front force demand exceeds the front grip, the front is held at its
                 limit and the rear lateral force (through FxR on the friction circle) closes the loop.
    The equilibrium (beta_eq, r_eq, Ux_eq, FxR_eq) comes from the table for the commanded (beta, R)."""

    def __init__(self, K_beta=2.0, K_r=4.0, K_Ux=0.423, p=P1, front_margin=1.0):
        self.Kb, self.Kr, self.Ku, self.p = K_beta, K_r, K_Ux, p
        self.table = EqTable(p); self.fm = front_margin; self.mode = 1

    def __call__(self, t, xhat, ref, dt, sat, R_meas=None):
        p = self.p; m, Iz, a, b = p["m"], p["Iz"], p["a"], p["b"]
        FzF, FzR = loads(p); mfF, mfR = p["mu"] * FzF, p["mu"] * FzR
        x_eq, u_eq = self.table(ref)
        beta, r, Ux = xhat
        e_b = beta - x_eq[0]
        e_r = r - (x_eq[1] + self.Kb * e_b)
        FxR = np.clip(u_eq[1] - m * self.Ku * (Ux - x_eq[2]), 0.0, 0.999 * mfR)
        FyR = np.sqrt(mfR**2 - FxR**2)                 # rear tire saturated in a drift
        # r_dot - K_beta*beta_dot = -K_r e_r  with the model's beta_dot, r_dot:
        c = -self.Kr * e_r - self.Kb * r
        FyF = (c + b * FyR / Iz + self.Kb * FyR / (m * Ux)) / (a / Iz - self.Kb / (m * Ux))
        self.mode = 1
        if abs(FyF) > self.fm * mfF:                   # mode 2: front saturated
            self.mode = 2
            FyF = np.sign(FyF) * self.fm * mfF
            FyR = (a * FyF / Iz - self.Kb * FyF / (m * Ux) - c) / (b / Iz + self.Kb / (m * Ux))
            FyR = np.clip(FyR, 0.0, mfR)
            FxR = np.sqrt(mfR**2 - FyR**2)
        # inverse brush tire for the front slip angle
        tan_a = -np.sign(FyF) * (3 * mfF / p["CF"]) * (1 - (1 - min(abs(FyF) / mfF, 1.0)) ** (1 / 3))
        delta = np.arctan(beta + a * r / Ux) - np.arctan(tan_a)
        return np.array([delta, FxR])


class PID:
    """Two SISO PID loops on (beta, R) with an input map W (see design.pid_structures).
    e = ref - y, z_dot = e, derivative on the filtered output. u = u_eq + W (K_P e + K_I z + K_D d)."""

    def __init__(self, dc, W, Kp, Ki, Kd, N=50.0, antiwindup=True):
        self.dc, self.W, self.Kp, self.Ki, self.Kd, self.N = dc, W, np.asarray(Kp), np.asarray(Ki), np.asarray(Kd), N
        self.z = np.zeros(2); self.w = None; self.aw = antiwindup

    def __call__(self, t, xhat, ref, dt, sat, R_meas=None):
        y = np.array([xhat[0], radius(xhat) if R_meas is None else R_meas])
        if self.w is None:
            self.w = y.copy()
        e = np.asarray(ref) - y
        d = -self.N * (y - self.w)
        self.w = self.w + dt * self.N * (y - self.w)
        if not (self.aw and sat):
            self.z = self.z + dt * e
        return self.dc["u_eq"] + self.W @ (self.Kp * e + self.Ki * self.z + self.Kd * d)
