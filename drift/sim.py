"""Nonlinear closed-loop simulation: RK4 plant at a fixed step, zero-order-hold inputs.

Sim state s = [beta, r, Ux, psi, X, Y]. The plant can differ from the design model:
other parameters (mu, m), exact kinematics, a constant body-frame side force, a world-fixed wind.
"""
import numpy as np
from .model import P1, loads, fiala, xi_rear, radius, speed

DELTA_MAX = np.deg2rad(23.0)      # steering lock
FX_FRAC = 0.98                    # drive force limit as a share of nominal rear mu*Fz


def u_limits(p=P1):
    return np.array([-DELTA_MAX, 0.0]), np.array([DELTA_MAX, FX_FRAC * p["mu"] * loads(p)[1]])


def plant(s, u, p=P1, exact=False, Fbody=(0.0, 0.0), wind=(0.0, 0.0)):
    """Returns s_dot and the lateral acceleration an accelerometer at the CG would read.
    Fbody = (Fx, Fy) constant force in the body frame [N]; wind = (force N, world direction rad)."""
    beta, r, Ux, psi = s[0], s[1], max(s[2], 0.5), s[3]
    delta, FxR = u
    FzF, FzR = loads(p)
    Uy = Ux * beta
    aF = np.arctan((Uy + p["a"] * r) / Ux) - delta
    aR = np.arctan((Uy - p["b"] * r) / Ux)
    FyF = fiala(aF, p["CF"], FzF, p["mu"])
    FyR = fiala(aR, p["CR"], FzR, p["mu"], xi_rear(FxR, p))
    Fbx = Fbody[0] + wind[0] * np.cos(wind[1] - psi)
    Fby = Fbody[1] + wind[0] * np.sin(wind[1] - psi)
    m = p["m"]
    cd = np.cos(delta) if exact else 1.0
    ay = (FyF * cd + FyR + Fby) / m
    Ux_dot = (FxR - FyF * np.sin(delta) + Fbx) / m + r * Ux * beta
    beta_dot = ay / Ux - r
    if exact:                       # beta = Uy/Ux exactly: beta_dot = Uy_dot/Ux - beta*Ux_dot/Ux
        beta_dot -= beta * Ux_dot / Ux
    r_dot = (p["a"] * FyF * cd - p["b"] * FyR) / p["Iz"]
    return np.array([beta_dot, r_dot, Ux_dot, r,
                     Ux * np.cos(psi) - Uy * np.sin(psi), Ux * np.sin(psi) + Uy * np.cos(psi)]), ay


def rk4(s, u, dt, **kw):
    k1 = plant(s, u, **kw)[0]
    k2 = plant(s + 0.5 * dt * k1, u, **kw)[0]
    k3 = plant(s + 0.5 * dt * k2, u, **kw)[0]
    k4 = plant(s + dt * k3, u, **kw)[0]
    return s + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


class Observer:
    """Luenberger observer, gain K designed on the design-center linear model (error matrix A + K C).

    nonlinear=True  (main):  xhat_dot = f(xhat, u) + K (h(xhat, u) - y)      copy of the nonlinear model
    nonlinear=False (comparison): xhat~_dot = A xhat~ + B u~ + K (C xhat~ + D u~ - y~)

    sensor "main": y = [r, Ux, ay].  sensor "gps": y = [r, Ux, R], used as [r, Ux, V = R r].
    A gain with four rows adds a constant-disturbance state d (unknown lateral acceleration at the
    CG, m/s^2, d_dot = 0): beta_dot gets d/Ux and ay gets d."""

    def __init__(self, dc, K, sensor="main", nonlinear=True, xhat0=None):
        self.nl, self.sensor = nonlinear, sensor
        self.K, self.x_eq, self.u_eq = np.asarray(K), dc["x_eq"], dc["u_eq"]
        self.aug = self.K.shape[0] == 4
        C, D = (dc["C_m"], dc["D_m"]) if sensor == "main" else (dc["C_v"], dc["D_v"])
        self.A, self.B, self.C, self.D = dc["A"], dc["B"], C, D
        if self.aug:
            self.A, self.C = augment_disturbance(dc["A"], C, self.x_eq[2], sensor)
            self.B = np.vstack([dc["B"], np.zeros((1, 2))])
        self.y_eq = dc["y_eq_main"] if sensor == "main" else dc["y_eq_gpsv"]
        self.xt = np.zeros(self.K.shape[0])
        if xhat0 is not None:
            self.xt[:3] = np.asarray(xhat0, float) - self.x_eq
        self.m = P1["m"]

    def xhat(self):
        return self.x_eq + self.xt[:3]

    def dhat(self):
        return self.xt[3] if self.aug else 0.0

    def step(self, u, y, dt):
        if self.sensor == "gps":
            y = np.array([y[0], y[1], y[2] * y[0]])
        if self.nl:
            xh = self.xhat()
            sd, ay = plant(np.r_[xh, 0.0, 0.0, 0.0], u, Fbody=(0.0, self.m * self.dhat()))
            yh = np.array([xh[1], xh[2], ay if self.sensor == "main" else speed(xh)])
            xdot = np.r_[sd[:3], 0.0] if self.aug else sd[:3]
            self.xt = self.xt + dt * (xdot + self.K @ (yh - y))
        else:
            ut = u - self.u_eq
            innov = self.C @ self.xt + self.D @ ut - (y - self.y_eq)
            self.xt = self.xt + dt * (self.A @ self.xt + self.B @ ut + self.K @ innov)


def augment_disturbance(A, C, Ux, sensor):
    """(A_e, C_e) for the state [x~, d]: d enters beta_dot as d/Ux and, for the main set, ay as d."""
    Ae = np.block([[A, np.array([[1.0 / Ux], [0.0], [0.0]])], [np.zeros((1, 4))]])
    Ce = np.hstack([C, np.array([[0.0], [0.0], [1.0 if sensor == "main" else 0.0]])])
    return Ae, Ce


def simulate(law, T, ref, dc, observer=None, sensor="main", p=P1, exact=False,
             Fside=lambda t: 0.0, wind=(0.0, 0.0), noise=None, x0=None, dt=1e-3, log_every=10, seed=0):
    """law(t, xhat, ref, dt, sat, R_meas) -> u.  ref(t) -> (beta_state_ref, R_ref).
    observer=None gives the law the true state (full-state feedback).
    noise = std of [r, Ux, third sensor] or None."""
    rng = np.random.default_rng(seed)
    x0 = dc["x_eq"] if x0 is None else x0
    s = np.r_[x0, 0.0, 0.0, 0.0]
    lo, hi = u_limits()
    n = int(round(T / dt)); log = []
    sat = False; u = dc["u_eq"].copy()
    for k in range(n + 1):
        t = k * dt
        kw = dict(p=p, exact=exact, Fbody=(0.0, Fside(t)), wind=wind)
        _, ay = plant(s, u, **kw)
        x = s[:3]
        y = np.array([x[1], x[2], ay if sensor == "main" else radius(x)])
        if noise is not None:
            y = y + rng.normal(0.0, noise)
        xh = x if observer is None else observer.xhat()
        rf = ref(t)
        Rm = y[2] if (sensor == "gps" and observer is not None) else None
        u_cmd = law(t, xh, rf, dt, sat, Rm)
        u = np.clip(u_cmd, lo, hi)
        sat = bool(np.any(u != u_cmd))
        if k % log_every == 0:
            log.append(np.r_[t, s, u, xh, rf, y, sat, 0.0 if observer is None else observer.dhat()])
        if observer is not None:
            observer.step(u, y, dt)
        s = rk4(s, u, dt, **kw)
        if not np.all(np.isfinite(s)) or abs(s[0]) > 3 or s[2] < 1.0:
            break                   # spun out or stopped
    L = np.array(log)
    out = dict(t=L[:, 0], x=L[:, 1:4], psi=L[:, 4], XY=L[:, 5:7], u=L[:, 7:9], xhat=L[:, 9:12],
               ref=L[:, 12:14], y=L[:, 14:17], sat=L[:, 17], dhat=L[:, 18], ok=len(log) == n // log_every + 1)
    out["beta_deg"] = np.rad2deg(np.arctan(out["x"][:, 0]))
    out["betahat_deg"] = np.rad2deg(np.arctan(out["xhat"][:, 0]))
    out["R"] = out["x"][:, 2] * np.sqrt(1 + out["x"][:, 0] ** 2) / out["x"][:, 1]
    return out
