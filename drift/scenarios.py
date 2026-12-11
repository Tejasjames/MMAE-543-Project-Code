"""Scenario and controller definitions shared by the run scripts, so every controller sees
identical conditions: same initial state, references, disturbances, noise seed, actuator limits."""
import json
import numpy as np
from .model import P1
from .design import load_dc
from .controllers import LQI, Stanford, PID
from .sim import simulate, Observer

tb = lambda deg: -np.tan(np.deg2rad(deg))          # drift angle (deg) -> state beta, left-hand circle
BETA0, R0 = 23.0, 12.0
MAIN_OBS = "main_fast_d"                           # nonlinear copy, fast poles, disturbance state
NOISE_STD = np.array([0.005, 0.05, 0.1])           # r rad/s, Ux m/s, third sensor (ay m/s^2 or R m)


def step_ref(b1=BETA0, R1=R0, t1=1.0):
    return lambda t: (tb(b1) if t >= t1 else tb(BETA0), R1 if t >= t1 else R0)


def schedule_ref(points):
    """points = [(t, drift angle deg, R), ...] in time order; the reference holds the last point reached."""
    def ref(t):
        b, R = BETA0, R0
        for tp, bp, Rp in points:
            if t >= tp:
                b, R = bp, Rp
        return tb(b), R
    return ref


def make_law(name, dc, g):
    w = g["weights"][g["chosen"]["lqi"]]; L, LI = np.array(w["L"]), np.array(w["L_I"])
    if name == "LQI":                       # main: fixed LTI design with constant reference feedforward
        return LQI(dc, L, LI, feedforward="linear")
    if name.startswith("LQI drive"):        # alternative weights, e.g. "LQI drive 300 N"
        w2 = g["weights"][name[4:]]
        return LQI(dc, np.array(w2["L"]), np.array(w2["L_I"]), feedforward="linear")
    if name == "LQI no integral":
        return LQI(dc, L, LI, feedforward="linear", integral=False)
    if name == "LQI integral only":         # no reference feedforward
        return LQI(dc, L, LI)
    if name == "LQI table ff":              # equilibrium scheduled from the nonlinear table
        return LQI(dc, L, LI, feedforward=True)
    if name == "LQR":                       # plain LQR, no integral state, with reference feedforward
        return LQI(dc, np.array(g["alternatives"]["lqr"]["L"]), np.zeros((2, 2)), feedforward="linear", integral=False)
    if name == "Pole placement":            # same structure as the LQI, gains from pole placement
        pp = g["alternatives"]["pole_placement"]
        return LQI(dc, np.array(pp["L"]), np.array(pp["L_I"]), feedforward="linear")
    if name == "Stanford":
        return Stanford()
    if name.startswith("PID"):
        p = g["pid"][name[-1] if name[-1] in "ABD" and len(name) > 3 else g["chosen"]["pid"]]
        return PID(dc, np.array(p["W"]), p["Kp"], p["Ki"], p["Kd"], N=g["pid_N"])
    raise KeyError(name)


def run(job):
    """job: dict(ctrl, T, ref=(b1, R1, t1) or schedule=[...], observer=name in gains.json or None
    (None = full-state feedback), nonlinear, and plant options p, exact, Fside, wind, noise, dx0)."""
    dc = load_dc(); g = json.load(open("gains.json"))
    law = make_law(job["ctrl"], dc, g)
    obs = job.get("observer", MAIN_OBS)
    sensor = "main" if obs is None else obs.split("_")[0]
    p = dict(P1); p.update(job.get("p", {}))
    x0 = dc["x_eq"] + np.array(job.get("dx0", [0.0, 0.0, 0.0]))
    observer = None if obs is None else Observer(dc, np.array(g["observer"][obs]["K"]), sensor,
                                                 nonlinear=job.get("nonlinear", True))
    F, tF = job.get("Fside", 0.0), job.get("tF", 1.0)
    W = job.get("wind", 0.0)
    ref = schedule_ref(job["schedule"]) if "schedule" in job else step_ref(*job.get("ref", (BETA0, R0, 1.0)))
    out = simulate(law, job["T"], ref, dc, observer=observer,
                   sensor=sensor, p=p, exact=job.get("exact", False),
                   Fside=lambda t: F if t >= tF else 0.0,
                   wind=(W, job.get("wind_dir", np.pi / 2)),
                   noise=NOISE_STD * job["noise"] if job.get("noise") else None, x0=x0, seed=job.get("seed", 0))
    out["job"] = job
    out["metrics"] = metrics(out, dc)
    return out


def metrics(o, dc):
    t = o["t"]; dt = t[1] - t[0]
    bref = np.rad2deg(np.arctan(o["ref"][:, 0])); Rref = o["ref"][:, 1]
    eb = o["beta_deg"] - bref; eR = o["R"] - Rref
    tail = t >= t[-1] - 2.0
    m = dict(ok=bool(o["ok"]), t_end=float(t[-1]),
             iae_beta=float(np.abs(eb).sum() * dt), iae_R=float(np.abs(eR).sum() * dt),
             ss_beta=float(eb[tail].mean()), ss_R=float(eR[tail].mean()),
             pp_beta=float(np.ptp(eb[tail])), pp_R=float(np.ptp(eR[tail])),
             max_beta=float(np.abs(eb).max()), max_R=float(np.abs(eR).max()),
             rms_delta=float(np.rad2deg(np.sqrt(np.mean((o["u"][:, 0] - dc["u_eq"][0]) ** 2)))),
             rms_Fx=float(np.sqrt(np.mean((o["u"][:, 1] - dc["u_eq"][1]) ** 2))),
             peak_delta=float(np.rad2deg(np.abs(o["u"][:, 0]).max())), peak_Fx=float(o["u"][:, 1].max()),
             sat_pct=float(100 * o["sat"].mean()),
             est_rms=float(np.sqrt(np.mean((o["beta_deg"] - o["betahat_deg"]) ** 2))),
             est_ss=float((o["beta_deg"] - o["betahat_deg"])[tail].mean()))
    # radius of the path actually driven: V / (r + d/dt of the drift angle). R = V/r responds as fast
    # as the yaw rate does; the path radius also needs the sideslip to settle.
    V = o["x"][:, 2] * np.sqrt(1 + o["x"][:, 0] ** 2)
    Rpath = V / (o["x"][:, 1] + np.gradient(np.arctan(o["x"][:, 0]), t))
    m["max_Rpath"] = float(np.abs(Rpath - Rref).max())
    m["peak_dFx"] = float(np.abs(o["u"][:, 1] - dc["u_eq"][1]).max())
    m["peak_ddelta"] = float(np.rad2deg(np.abs(o["u"][:, 0] - dc["u_eq"][0]).max()))
    # step response numbers for whichever reference moved
    for key, y, r in (("beta", o["beta_deg"], bref), ("R", o["R"], Rref), ("Rpath", Rpath, Rref)):
        step = r[-1] - r[0]
        if abs(step) > 1e-9:
            i0 = np.argmax(np.abs(r - r[0]) > 1e-12); e = (y - r[-1]) / step
            outside = np.where(np.abs(e[i0:]) > 0.05)[0]
            m["ts_" + key] = float(t[i0 + outside[-1] + 1] - t[i0]) if len(outside) and i0 + outside[-1] + 1 < len(t) else (0.0 if not len(outside) else float("nan"))
            m["os_" + key] = float(100 * max(0.0, ((y[i0:] - r[0]) / step).max() - 1.0))
    return m
