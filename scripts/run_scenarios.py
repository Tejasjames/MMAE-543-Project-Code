"""Step 4: every scenario, every controller, same conditions, nonlinear model.
Writes results/<scenario>__<controller>.npz and results/metrics.json."""
import json, os, sys
from multiprocessing import Pool
import numpy as np
import os, sys
sys.path.insert(0, os.getcwd())             # repository root, so the drift package is found
from drift.scenarios import run

CTRL = ["LQI", "Stanford", "PID"]
jobs = {}


def add(scn, ctrl, **kw):
    jobs[f"{scn}__{ctrl}"] = dict(ctrl=ctrl, **kw)


for c in CTRL:
    # nominal scenarios
    add("hold", c, T=10, dx0=[0.05, 0.05, -0.5])                 # start off the equilibrium; observer starts at x_eq
    add("beta_step", c, T=10, ref=(26.0, 12.0, 1.0))
    add("R_step", c, T=12, ref=(23.0, 14.0, 1.0))
    add("multi_step", c, T=30, schedule=[(2, 26, 12), (8, 26, 14), (14, 20, 14), (20, 20, 11), (26, 23, 12)])
    add("side_force", c, T=15, Fside=800.0)                      # constant body-frame side force from t = 1 s
    add("wind", c, T=40, wind=800.0)                             # world-fixed wind, 800 N
    # robustness: the plant differs from the design model from t = 0
    add("mu_minus20", c, T=25, p=dict(mu=0.55 * 0.8))
    add("mu_plus20", c, T=25, p=dict(mu=0.55 * 1.2))
    add("mass_minus10", c, T=25, p=dict(m=1724.0 * 0.9))
    add("mass_plus10", c, T=25, p=dict(m=1724.0 * 1.1))
    add("exact_kin", c, T=25, exact=True)
    add("noise", c, T=20, noise=1.0, ref=(26.0, 12.0, 5.0))
    # same tests with the true state fed back (no estimator), to separate controller from estimator
    add("full_state_beta_step", c, T=10, ref=(26.0, 12.0, 1.0), observer=None)
    add("full_state_side_force", c, T=15, Fside=800.0, observer=None)
    add("full_state_mu_minus20", c, T=25, p=dict(mu=0.55 * 0.8), observer=None)
    # observer without the disturbance state
    add("plainobs_side_force", c, T=15, Fside=800.0, observer="main_fast")
    add("plainobs_mu_minus20", c, T=25, p=dict(mu=0.55 * 0.8), observer="main_fast")
    add("plainobs_mu_plus20", c, T=25, p=dict(mu=0.55 * 1.2), observer="main_fast")
# integral action on/off; reference handling options
for scn, kw in (("side_force", dict(T=15, Fside=800.0)), ("wind", dict(T=40, wind=800.0)),
                ("mu_minus20", dict(T=25, p=dict(mu=0.55 * 0.8))), ("full_state_side_force", dict(T=15, Fside=800.0, observer=None))):
    add(scn, "LQI no integral", **kw)
for v in ("LQI integral only", "LQI table ff"):
    add("beta_step", v, T=10, ref=(26.0, 12.0, 1.0))
    add("R_step", v, T=12, ref=(23.0, 14.0, 1.0))
# alternatives to the LQI
for v in ("LQR", "Pole placement"):
    add("hold", v, T=10, dx0=[0.05, 0.05, -0.5])
    add("beta_step", v, T=10, ref=(26.0, 12.0, 1.0))
    add("R_step", v, T=12, ref=(23.0, 14.0, 1.0))
    add("side_force", v, T=15, Fside=800.0)
    add("mu_minus20", v, T=25, p=dict(mu=0.55 * 0.8))
# alternative LQI weights (drive force more expensive)
for v in ("LQI drive 1000 N", "LQI drive 300 N"):
    add("beta_step", v, T=10, ref=(26.0, 12.0, 1.0))
    add("R_step", v, T=12, ref=(23.0, 14.0, 1.0))
    add("side_force", v, T=15, Fside=800.0)
    add("mu_minus20", v, T=25, p=dict(mu=0.55 * 0.8))
    add("mu_plus20", v, T=25, p=dict(mu=0.55 * 1.2))
# PID structures
for s_ in "ABD":
    add("beta_step", f"PID {s_}", T=10, ref=(26.0, 12.0, 1.0))
    add("R_step", f"PID {s_}", T=12, ref=(23.0, 14.0, 1.0))
    add("side_force", f"PID {s_}", T=15, Fside=800.0)
# observer comparisons (LQI in the loop): poles and sensor sets with noise, linear vs nonlinear copy
for obs in ("main_fast_d", "main_slow_d", "main_fast", "main_slow", "gps_fast", "gps_slow"):
    add(f"obs_{obs}_noise", "LQI", T=20, noise=1.0, observer=obs, dx0=[0.05, 0.05, -0.5])
    add(f"obs_{obs}_clean", "LQI", T=10, observer=obs, dx0=[0.05, 0.05, -0.5])
for obs in ("main_fast_d", "main_fast", "gps_fast"):
    add(f"obs_{obs}_linear_beta_step", "LQI", T=10, ref=(26.0, 12.0, 1.0), observer=obs, nonlinear=False)
    add(f"obs_{obs}_linear_R_step", "LQI", T=12, ref=(23.0, 14.0, 1.0), observer=obs, nonlinear=False)
add("obs_gps_fast_side_force", "LQI", T=15, Fside=800.0, observer="gps_fast")
add("obs_gps_fast_mu_minus20", "LQI", T=25, p=dict(mu=0.55 * 0.8), observer="gps_fast")
add("obs_gps_fast_beta_step", "LQI", T=10, ref=(26.0, 12.0, 1.0), observer="gps_fast")


def work(item):
    name, job = item
    o = run(job)
    np.savez_compressed(f"results/{name}.npz", **{k: v for k, v in o.items() if isinstance(v, np.ndarray)})
    return name, o["metrics"]


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    with Pool() as pool:
        res = dict(pool.map(work, list(jobs.items()), chunksize=1))
    json.dump(dict(jobs=jobs, metrics=res), open("results/metrics.json", "w"), indent=1)
    cols = ["ok", "iae_beta", "iae_R", "ss_beta", "ss_R", "max_beta", "max_R", "rms_delta", "rms_Fx", "peak_delta", "peak_Fx", "sat_pct", "est_rms", "est_ss"]
    print(f"{'run':42s}" + "".join(f"{c:>11s}" for c in cols) + "   ts_b  os_b  ts_R  os_R")
    for k, m in res.items():
        print(f"{k:42s}" + "".join(f"{m[c]:11.3f}" if not isinstance(m[c], bool) else f"{str(m[c]):>11s}" for c in cols)
              + "".join(f"{m.get(c, float('nan')):6.2f}" for c in ("ts_beta", "os_beta", "ts_R", "os_R")))
