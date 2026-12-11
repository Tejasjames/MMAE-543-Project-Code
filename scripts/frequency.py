"""Frequency-domain analysis at the design center, loop broken at the plant input.

For each controller the compensator from the measured outputs y = [r, Ux, ay] to u (observer with
disturbance state + control law) is put in series with the plant. With negative-feedback loop
transfer L(s), S = (I + L)^-1 and T = L (I + L)^-1. Reports closed-loop eigenvalues of the full
output-feedback loop, peak singular values of S and T, the multiloop margin they guarantee, and
classical gain and phase margins one input channel at a time (other channel closed).
Writes results/frequency.json."""
import json, os
import numpy as np
import os, sys
sys.path.insert(0, os.getcwd())             # repository root, so the drift package is found
from drift.freq import loop, sensitivity, W

np.set_printoptions(precision=3, suppress=True, linewidth=160)
out = {"w": W.tolist()}
g = json.load(open("gains.json"))
gains = lambda nm: dict(L=np.array(g["weights"][nm]["L"]), LI=np.array(g["weights"][nm]["L_I"]))
for name, kind, fs, kw in (("LQI, full state", "LQI", True, {}), ("LQI", "LQI", False, {}), ("Stanford", "Stanford", False, {}), ("PID", "PID", False, {}),
                           ("LQI drive 1000 N", "LQI", False, gains("drive 1000 N")), ("LQI drive 300 N", "LQI", False, gains("drive 300 N")),
                           ("LQI drive 1000 N, full state", "LQI", True, gains("drive 1000 N")), ("LQI drive 300 N, full state", "LQI", True, gains("drive 300 N"))):
    Aol, Bol, Col = loop(kind, fs, **kw)
    ev = np.sort_complex(np.linalg.eigvals(Aol + Bol @ Col))
    sS, sT, l1, l2 = sensitivity(Aol, Bol, Col)
    res = dict(eig=[[e.real, e.imag] for e in ev], stable=bool(ev.real.max() < 0), slowest=float(ev.real.max()),
               S_peak=float(sS.max()), w_S_peak=float(W[sS.argmax()]), T_peak=float(sT.max()),
               sigma_S=sS.tolist(), sigma_T=sT.tolist())
    alpha = 1 / sS.max()                                # min singular value of I + L
    res["multiloop_gain_margin"] = [float(1 / (1 + alpha)), float(1 / (1 - alpha)) if alpha < 1 else float("inf")]
    res["multiloop_phase_margin_deg"] = float(np.rad2deg(2 * np.arcsin(min(alpha, 2.0) / 2)))
    print(f"== {name} ==")
    print("closed-loop eig:", ev)
    print("stable: %s  slowest pole %.3f  peak sigma(S) %.3f at %.2f rad/s  peak sigma(T) %.3f" % (res["stable"], res["slowest"], res["S_peak"], res["w_S_peak"], res["T_peak"]))
    print("guaranteed simultaneous margins at the plant input: gain x%.2f to x%.2f, phase +-%.1f deg" % (*res["multiloop_gain_margin"], res["multiloop_phase_margin_deg"]))
    for ch, l in (("delta", np.array(l1)), ("FxR", np.array(l2))):
        ph = np.unwrap(np.angle(l)); mag = np.abs(l)
        gms = []                                         # gain factors at phase crossings of -180 (mod 360)
        k = np.round((ph + np.pi) / (2 * np.pi))
        f = ph + np.pi - 2 * np.pi * k
        for i in np.where(np.sign(f[:-1]) * np.sign(f[1:]) < 0)[0]:
            if abs(f[i + 1] - f[i]) < 1.0:
                gms.append((float(1 / mag[i]), float(W[i])))
        up = [gm for gm, _ in gms if gm > 1]; dn = [gm for gm, _ in gms if gm < 1]
        pms = []
        for i in np.where(np.sign(mag[:-1] - 1) * np.sign(mag[1:] - 1) < 0)[0]:
            pm = np.rad2deg(np.angle(l[i])) + 180.0
            pm = abs((pm + 180.0) % 360.0 - 180.0)      # angular distance from -1 (loops are open-loop unstable)
            pms.append((float(pm), float(W[i])))
        pm_min = min(pms, key=lambda t: abs(t[0])) if pms else (float("inf"), float("nan"))
        res[f"margins_{ch}"] = dict(gain_up=min(up) if up else float("inf"), gain_down=max(dn) if dn else 0.0,
                                    phase_deg=pm_min[0], w_crossover=pm_min[1])
        print(f"  {ch:5s} loop: gain margin up x%.2f, down x%.2f; phase margin %.1f deg at %.2f rad/s" % (
            res[f"margins_{ch}"]["gain_up"], res[f"margins_{ch}"]["gain_down"], pm_min[0], pm_min[1]))
    out[name] = res
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/frequency.json", "w"), indent=1)
