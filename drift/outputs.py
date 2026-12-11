"""Output maps and their Jacobians for the P1 drift model.

Tracked outputs     y_r = [beta, R]        (R = V/r, V = Ux*sqrt(1+beta^2))
Main sensor set     y_m = [r, Ux, ay]      (IMU + wheel speed; beta and R are estimated)
GPS sensor set      y_g = [r, Ux, R]       (alternative, for the sensor-set comparison)
GPS set as used by the observer  y_v = [r, Ux, V] with V = R*r formed from the measured R and r
(R = V/r is strongly nonlinear in r; an observer gain designed on C_g loses stability away from
the design radius, the same information taken as V does not).

ay is the lateral acceleration consistent with the model's beta equation (eq. 2.23):
ay = (FyF + FyR)/m = Ux*(beta_dot + r). It depends on the inputs, so D_m != 0.
"""
import numpy as np
from .model import P1, forces, radius, speed


def h_track(x, u, p=P1):
    return np.array([x[0], radius(x)])


def h_main(x, u, p=P1):
    FyF, FyR, _, _ = forces(x, u, p)
    return np.array([x[1], x[2], (FyF + FyR) / p["m"]])


def h_gps(x, u, p=P1):
    return np.array([x[1], x[2], radius(x)])


def h_gpsv(x, u, p=P1):
    return np.array([x[1], x[2], speed(x)])


def out_jacobians(h, x, u, p=P1, eps=1e-6):
    """C = dh/dx, D = dh/du by central differences."""
    x = np.asarray(x, float); u = np.asarray(u, float)
    ny = len(h(x, u, p))
    C = np.zeros((ny, 3)); D = np.zeros((ny, 2))
    for i in range(3):
        dx = np.zeros(3); dx[i] = eps * max(1.0, abs(x[i]))
        C[:, i] = (h(x + dx, u, p) - h(x - dx, u, p)) / (2 * dx[i])
    for j in range(2):
        du = np.zeros(2); du[j] = eps * max(1.0, abs(u[j]))
        D[:, j] = (h(x, u + du, p) - h(x, u - du, p)) / (2 * du[j])
    return C, D
