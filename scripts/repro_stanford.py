"""Step 0a: model check. Reproduces Stanford's published drift equilibrium for the P1 car
(delta = -12 deg, Ux = 8 m/s; Hindiyeh 2013) with the model in drift/model.py and prints the
equilibrium, tire slip angles, tire forces, A, B and the open-loop eigenvalues."""
import numpy as np
from scipy.optimize import fsolve
import os, sys
sys.path.insert(0, os.getcwd())             # repository root, so the drift package is found
from drift.model import P1, f, forces, jacobians, beta_deg, speed, radius, loads

d = np.deg2rad(-12.0); Ux = 8.0


def eqs(z):
    """State derivative at fixed steer angle and speed; zero at the equilibrium."""
    beta, r, Fx = z
    return f([beta, r, Ux], [d, Fx])


z, info, ier, msg = fsolve(eqs, (-0.35, 0.6, 2000.0), full_output=True)
x = np.array([z[0], z[1], Ux]); u = np.array([d, z[2]])
FyF, FyR, aF, aR = forces(x, u)
FzF, FzR = loads(P1)
print("converged", ier, "residual", np.abs(eqs(z)).max())
print("beta deg (atan)", beta_deg(x), " r", z[1], " FxR", z[2])
print("V", speed(x), " R", radius(x))
print("aF deg", np.rad2deg(aF), "aR deg", np.rad2deg(aR))
print("FyF", FyF, " muFzF", P1['mu']*FzF, " FyR", FyR, " rear circle", np.sqrt((P1['mu']*FzR)**2 - z[2]**2))
A, B = jacobians(x, u)
print("A", A); print("B", B)
print("eig", np.linalg.eigvals(A))
