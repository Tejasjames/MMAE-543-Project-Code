"""Skid-pad drift equilibria: given sideslip beta and radius R, solve for r, Ux, delta, FxR."""
import numpy as np
from scipy.optimize import fsolve
from .model import P1, f, forces, loads, jacobians


def skidpad_eq(beta_deg, R, p=P1, guess=None):
    """beta_deg = drift angle magnitude (deg, Stanford's arctan convention); left-hand circle
    with Stanford's signs (beta < 0, r > 0, delta < 0 = countersteer)."""
    beta = -np.tan(np.deg2rad(beta_deg))
    def eqs(z):
        r, Ux, d, Fx = z
        V = Ux * np.sqrt(1 + beta**2)
        return np.r_[f([beta, r, Ux], [d, Fx], p), V / r - R]
    if guess is None:
        V0 = np.sqrt(0.9 * p["mu"] * p["g"] * R)
        guess = (V0 / R, V0 * np.cos(np.arctan(beta)), np.deg2rad(-10), 2000.0)
    z, info, ier, msg = fsolve(eqs, guess, full_output=True, xtol=1e-12)
    ok = ier == 1 and np.abs(eqs(z)).max() < 1e-6 and z[1] > 0 and z[0] > 0
    r, Ux, d, Fx = z
    return ok, np.array([beta, r, Ux]), np.array([d, Fx])


def limits(x, u, p=P1):
    """Margins used to define the allowed (beta, R) region."""
    FzF, FzR = loads(p)
    FyF, FyR, aF, aR = forces(x, u, p)
    tslF = 3 * p["mu"] * FzF / p["CF"]
    return dict(
        delta_deg=np.rad2deg(u[0]),
        Fx_ratio=u[1] / (p["mu"] * FzR),          # share of rear grip used for drive
        front_use=abs(FyF) / (p["mu"] * FzF),     # share of front grip used
        front_sat=abs(np.tan(aF)) >= tslF,
        rear_sat=abs(np.tan(aR)) >= 3 * np.sqrt(max((p["mu"]*FzR)**2-u[1]**2,0)) / p["CR"],
        V=x[2] * np.sqrt(1 + x[0]**2),
    )
