"""Friction sweep: for each controller, hold the design-center drift on a plant whose friction
coefficient differs from the design value. Also checks whether a drift equilibrium at (23 deg, 12 m)
exists inside the actuator limits for each friction value. Writes results/mu_sweep.json."""
import json, os
from multiprocessing import Pool
import numpy as np
import os, sys
sys.path.insert(0, os.getcwd())             # repository root, so the drift package is found
from drift.model import P1
from drift.equilibria import skidpad_eq, limits
from drift.scenarios import run

FACTORS = np.round(np.arange(0.50, 1.501, 0.05), 2)
CTRL = ["LQI", "Stanford", "PID"]


def work(item):
    c, f = item
    m = run(dict(ctrl=c, T=30, p=dict(mu=P1["mu"] * f)))["metrics"]
    return c, f, m


def holds(m):
    return bool(m["ok"] and abs(m["ss_beta"]) < 3.0 and abs(m["ss_R"]) < 1.0 and m["pp_beta"] < 0.5 and m["sat_pct"] < 20.0)


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    eq = {}
    print("Equilibrium at (23 deg, 12 m) on the true plant:")
    for f in FACTORS:
        p = dict(P1); p["mu"] = P1["mu"] * f
        ok, x, u = skidpad_eq(23.0, 12.0, p)
        if ok:
            lim = limits(x, u, p)
            eq[str(f)] = dict(ok=True, delta_deg=lim["delta_deg"], FxR=u[1], Ux=x[2], front_use=lim["front_use"], Fx_ratio=lim["Fx_ratio"])
            print(f"  mu x{f:4.2f} = {p['mu']:.3f}: delta {lim['delta_deg']:6.2f} deg, Ux {x[2]:5.2f} m/s, FxR {u[1]:6.0f} N, front grip {100*lim['front_use']:.1f}%")
        else:
            eq[str(f)] = dict(ok=False); print(f"  mu x{f:4.2f}: no equilibrium")
    with Pool() as pool:
        res = pool.map(work, [(c, float(f)) for c in CTRL for f in FACTORS], chunksize=1)
    out = {c: {} for c in CTRL}
    for c, f, m in res:
        m["holds"] = holds(m); out[c][str(f)] = m
    print("\nmu factor   " + "".join(f"{c:>34s}" for c in CTRL))
    print("            " + "   holds  ss_beta   ss_R   sat%   " * 3)
    for f in FACTORS:
        print(f"{f:8.2f}    " + "".join("   %-5s %7.2f %7.2f %6.1f   " % (out[c][str(f)]["holds"], out[c][str(f)]["ss_beta"], out[c][str(f)]["ss_R"], out[c][str(f)]["sat_pct"]) for c in CTRL))
    for c in CTRL:
        ok = [f for f in FACTORS if out[c][str(f)]["holds"]]
        # contiguous range around 1.0
        lo = hi = 1.0
        for f in sorted(FACTORS[FACTORS <= 1.0])[::-1]:
            if out[c][str(f)]["holds"]: lo = f
            else: break
        for f in sorted(FACTORS[FACTORS >= 1.0]):
            if out[c][str(f)]["holds"]: hi = f
            else: break
        out[c]["range"] = [float(lo), float(hi)]
        print(f"{c}: holds the drift for mu factor {lo:.2f} to {hi:.2f} (mu {P1['mu']*lo:.3f} to {P1['mu']*hi:.3f})")
    json.dump(dict(equilibrium=eq, sweep=out, factors=FACTORS.tolist()), open("results/mu_sweep.json", "w"), indent=1)
