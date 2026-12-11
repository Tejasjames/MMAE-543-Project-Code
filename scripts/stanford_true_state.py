"""Fairness check for the Stanford baseline: region of attraction and friction sweep repeated with
the true state fed to the law (no observer), next to the observer-in-the-loop results, to separate
the effect of the control structure from the effect of the estimator.
Needs results/roa.json (roa.py) and results/mu_sweep.json (robustness.py). Writes results/stanford_true_state.json."""
import json
from multiprocessing import Pool
import numpy as np
import os, sys
sys.path.insert(0, os.getcwd())             # repository root, so the drift package is found
from drift.design import load_dc
from drift.model import P1
from drift.scenarios import make_law, run, tb
from drift.sim import simulate
from roa import BET, RR, T_END
from robustness import FACTORS, holds


def roa_work(item):
    b, r = item
    dc = load_dc(); g = json.load(open("gains.json"))
    o = simulate(make_law("Stanford", dc, g), T_END, lambda t: (tb(23.0), 12.0), dc, observer=None,
                 x0=np.array([tb(b), r, dc["x_eq"][2]]), dt=2e-3, log_every=5)
    return bool(o["ok"] and abs(o["beta_deg"][-1] + 23.0) < 0.5 and abs(o["R"][-1] - 12.0) < 0.3 and np.ptp(o["beta_deg"][-50:]) < 0.2)


def mu_work(f):
    return run(dict(ctrl="Stanford", T=30, observer=None, p=dict(mu=P1["mu"] * f)))["metrics"]


if __name__ == "__main__":
    dc = load_dc()
    with Pool() as pool:
        conv = pool.map(roa_work, [(float(b), float(r)) for r in RR for b in BET], chunksize=8)
        mus = pool.map(mu_work, [float(f) for f in FACTORS])
    G = np.array(conv).reshape(len(RR), len(BET)); G0 = np.array(json.load(open("results/roa.json"))["grid"]["Stanford"]) > 0
    ic = np.argmin(abs(RR - dc["x_eq"][1]))
    print(f"Region of attraction, Stanford, {len(BET)} x {len(RR)} grid: drift angle {BET[0]:.0f} to {BET[-1]:.0f} deg step {BET[1]-BET[0]:.0f}, "
          f"yaw rate {RR[0]:.2f} to {RR[-1]:.2f} rad/s step {RR[1]-RR[0]:.2f}, Ux = {dc['x_eq'][2]:.3f} m/s")
    for name, g in (("observer in the loop", G0), ("true state", G)):
        print(f"  {name:21s}: {int(g.sum())} of {g.size} ({100*g.mean():.0f}%); at r_eq row: {BET[g[ic]].min():.0f} to {BET[g[ic]].max():.0f} deg; "
              f"largest initial drift angle that converges for any yaw rate: {BET[g.any(axis=0)].max():.0f} deg")
    print(f"  points that converge only with true state: {int((G & ~G0).sum())}; only with observer: {int((G0 & ~G).sum())}")
    old = json.load(open("results/mu_sweep.json"))["sweep"]["Stanford"]
    print("\nFriction sweep, Stanford, hold (23 deg, 12 m) for 30 s. Columns: holds, final drift-angle error deg, final radius error m, % of time at a limit")
    print("mu factor        observer in the loop              true state")
    for f, m in zip(FACTORS, mus):
        m["holds"] = holds(m); o = old[str(f)]
        print(f"{f:8.2f}    " + "".join("   %-5s %7.2f %7.2f %6.1f   " % (x["holds"], x["ss_beta"], x["ss_R"], x["sat_pct"]) for x in (o, m)))
    json.dump(dict(roa_true=G.tolist(), mu_true={str(f): m for f, m in zip(FACTORS, mus)}), open("results/stanford_true_state.json", "w"), indent=1)
