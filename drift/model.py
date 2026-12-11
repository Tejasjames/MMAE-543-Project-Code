"""Stanford P1 three-state bicycle model (Hindiyeh 2013, eqs. 2.4-2.23).

States x = [beta, r, Ux]  (beta = Uy/Ux small-angle form, rad; r rad/s; Ux m/s)
Inputs u = [delta, FxR]   (front steer rad; rear drive force N)
"""
import numpy as np

# P1 parameters, Hindiyeh Table 2.2 (p. 42)
P1 = dict(m=1724.0, Iz=1300.0, a=1.35, b=1.15, CF=120e3, CR=175e3, mu=0.55, g=9.81)


def loads(p):
    L = p["a"] + p["b"]
    return p["m"] * p["g"] * p["b"] / L, p["m"] * p["g"] * p["a"] / L


def fiala(alpha, C, Fz, mu, xi=1.0):
    """Brush (Fiala) lateral force, eq. 2.4/2.14 with friction-circle factor xi."""
    mf = xi * mu * Fz
    t = np.tan(alpha)
    tsl = 3.0 * mf / C
    if abs(t) < tsl:
        return -C * t + C**2 / (3 * mf) * abs(t) * t - C**3 / (27 * mf**2) * t**3
    return -mf * np.sign(alpha)


def xi_rear(FxR, p):
    FzR = loads(p)[1]
    return np.sqrt(max((p["mu"] * FzR) ** 2 - FxR**2, 1e-12)) / (p["mu"] * FzR)


def forces(x, u, p=P1):
    beta, r, Ux = x
    delta, FxR = u
    FzF, FzR = loads(p)
    Uy = Ux * beta
    aF = np.arctan((Uy + p["a"] * r) / Ux) - delta
    aR = np.arctan((Uy - p["b"] * r) / Ux)
    FyF = fiala(aF, p["CF"], FzF, p["mu"])
    FyR = fiala(aR, p["CR"], FzR, p["mu"], xi_rear(FxR, p))
    return FyF, FyR, aF, aR


def f(x, u, p=P1):
    """xdot = f(x, u), eq. 2.23."""
    beta, r, Ux = x
    delta, FxR = u
    FyF, FyR, _, _ = forces(x, u, p)
    m, Iz, a, b = p["m"], p["Iz"], p["a"], p["b"]
    return np.array([
        (FyF + FyR) / (m * Ux) - r,
        (a * FyF - b * FyR) / Iz,
        (FxR - FyF * np.sin(delta)) / m + r * Ux * beta,
    ])


def speed(x):
    beta, r, Ux = x
    return Ux * np.sqrt(1.0 + beta**2)


def radius(x):
    return speed(x) / x[1]


def beta_deg(x):
    """Sideslip angle as reported by Stanford: arctan(Uy/Ux)."""
    return np.rad2deg(np.arctan(x[0]))


def jacobians(x, u, p=P1, h=1e-6):
    """A = df/dx, B = df/du by central differences."""
    x = np.asarray(x, float); u = np.asarray(u, float)
    A = np.zeros((3, 3)); B = np.zeros((3, 2))
    for i in range(3):
        dx = np.zeros(3); dx[i] = h * max(1.0, abs(x[i]))
        A[:, i] = (f(x + dx, u, p) - f(x - dx, u, p)) / (2 * dx[i])
    for j in range(2):
        du = np.zeros(2); du[j] = h * max(1.0, abs(u[j]))
        B[:, j] = (f(x, u + du, p) - f(x, u - du, p)) / (2 * du[j])
    return A, B
