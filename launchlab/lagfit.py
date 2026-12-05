#!/usr/bin/env python3
"""launchlab.lagfit -- the ball's magnetisation lag, separated from the force scale.

    python -m launchlab.lagfit [--decel -1.1] [--boot 200]

The kicker session (omnimarble-vbench, 2026-11-29, fixed timing, the coil observer placing every
shot) left the lag bracketed at 250-350 us, because a longer lag and a larger force scale fit a
1500 us pulse alike. They do not fit a SHORT pulse alike: a lag takes a fixed time off the front
of every pulse, a scale multiplies them all. So:

  1. for each trial lag, the force scale and one position shift are fitted on the 1500 us
     shots only (all voltages);
  2. with those fixed, each shorter pulse (250, 500, 1000 us) is predicted and compared.

If one lag made every pulse length come out right, that would be the lag. It does not (2026-12-05):
250 us wants ~300 us, 500 us wants ~600, 1000 us is 15 % low at any of them. A first-order lag
describes the 1500 us operating point (with its scale) and not the pulse-length dependence to
better than ~15 %. Bootstrap over shots for the intervals. Each shot is placed by the sense coils, carried to the
gate at --decel (the measured -1.1 m/s2 for these kicked balls; the firmware's observer used
-0.7 that day, 0.4 mm different).

A kick here is the shot's speed gain less an unfired roll's at the same speed (the convention of
every sweep; LAUNCHLAB finding 12 for what that assumes).
"""
import argparse
import os
import re

import numpy as np
from scipy.optimize import least_squares

from . import design as D

EDGE = 0.5 * 14 * 1.2375                 # the copper's edge from the coil's centre, mm
START, END = "sha 2547b237ebc7", "> coiltrig alt"
X1_MM = -(22.78 + 26.6)                  # CH1 that day (kicker rig)
OG = np.arange(-30.0, 24.1, 1.0)         # model offsets, mm past the copper's edge
LAGS = (100, 200, 300, 400, 500, 600)
PULSES = (250, 500, 1000, 1500)


def num(x):
    try:
        return float(x)
    except ValueError:
        return None


def load(vbench, decel):
    L = open(os.path.join(vbench, "logs", "console.log"), encoding="utf-8", errors="replace").read().splitlines()
    i0 = max(i for i, ln in enumerate(L) if START in ln)
    i1 = min(i for i, ln in enumerate(L) if END in ln and i > i0)
    rows, on, bank = [], None, None
    for ln in L[i0:i1]:
        m = re.search(r"> shot (\d+)", ln)
        if m:
            on = int(m.group(1))
            continue
        if re.search(r"> roll", ln):
            on = 0
            continue
        m = re.search(r"bank (?:pre-fire|at roll):\s*([\d.]+) V", ln)
        if m:
            bank = float(m.group(1))
            continue
        k = ln.find("COILOBS|")
        if k < 0:
            continue
        f = ln[k:].strip().split("|")
        r = dict(trig=f[2], on=on, bank=bank, v_last=num(f[4]), v_coil=num(f[6]), dv=num(f[13]),
                 t0=num(f[15]), t1=num(f[16]))
        if None in (r["v_last"], r["v_coil"], r["t0"], r["t1"]) or r["v_coil"] < 0.7:
            continue                               # the gentle-kick balls: too long a carry to place
        dt01, dt = (r["t1"] - r["t0"]) * 1e-6, -r["t1"] * 1e-6
        r["x"] = X1_MM + ((r["v_coil"] + decel * dt01 / 2) * dt + 0.5 * decel * dt * dt) * 1000.0
        rows.append(r)
    rolls = [r for r in rows if r["trig"] == "roll" and r["dv"] is not None]
    base = np.polyfit([r["v_last"] for r in rolls], [r["dv"] for r in rolls], 1)
    shots = [r for r in rows if r["trig"] != "roll" and r["dv"] is not None and r["on"] and r["bank"]]
    for r in shots:
        r["y"] = r["dv"] - float(np.polyval(base, r["v_last"]))
        r["V"] = min((30, 40, 50, 55), key=lambda V: abs(V - r["bank"]))
    return shots, len(rolls)


def grids(shots):
    """{(V, on_us, lag): model dv over OG} at each group's own mean bank voltage and speed."""
    v_med = float(np.median([r["v_coil"] for r in shots]))
    out = {}
    for key in sorted({(r["V"], r["on"]) for r in shots}):
        vb = float(np.mean([r["bank"] for r in shots if (r["V"], r["on"]) == key]))
        st = D.Stage(bank_v=vb, on_us=float(key[1]))
        for lag in LAGS:
            out[key + (lag,)] = np.array([D.stage_kick(st, v_med, offsets=[o], force_scale=1.0, lag_us=float(lag))["dv"] for o in OG])
    return out, v_med


def fit(shots, G, idx):
    """Per lag: (scale, shift) from the long pulses, then measured / predicted for each pulse
    length with those fixed. idx selects the shots (bootstrap)."""
    x = np.array([shots[i]["x"] for i in idx])
    y = np.array([shots[i]["y"] for i in idx])
    key = [(shots[i]["V"], shots[i]["on"]) for i in idx]
    on = np.array([k[1] for k in key])
    long_ = on >= 1500
    res = {}
    for lag in LAGS:
        def model(p, sel):
            return np.array([p[1] * np.interp(x[j] + EDGE + p[0], OG, G[key[j] + (lag,)]) for j in np.where(sel)[0]])
        p = least_squares(lambda p: model(p, long_) - y[long_], [0.0, 1.0], loss="huber", f_scale=0.3,
                          bounds=([-6, 0.3], [6, 2.5])).x
        ratio = {}
        for o in PULSES:
            m = on == o
            pr = model(p, m)
            ratio[o] = float(np.sum(pr * y[m]) / np.sum(pr * pr)) if m.any() else float("nan")
        res[lag] = (p[1], p[0], ratio)
    return res


def lag_for(res, pulse):
    """The lag at which that pulse length comes out right (its ratio rises with the lag)."""
    lags = np.array(LAGS, float)
    r = np.array([res[l][2][pulse] for l in LAGS])
    if not (np.nanmin(r) < 1.0 < np.nanmax(r)):
        return float("nan")
    return float(np.interp(1.0, r, lags))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--vbench", default=D.VBENCH)
    ap.add_argument("--decel", type=float, default=-1.1)
    ap.add_argument("--boot", type=int, default=200)
    a = ap.parse_args()
    shots, n_rolls = load(a.vbench, a.decel)
    G, v_med = grids(shots)
    n = len(shots)
    res = fit(shots, G, np.arange(n))
    print("%d shots placed by the sense coils (%d unfired rolls for the baseline); ball at %.2f m/s; carried at %+.1f m/s2"
          % (n, n_rolls, v_med, a.decel))
    by = {}
    for r in shots:
        by.setdefault((r["V"], r["on"]), []).append(r)
    print("groups: " + ", ".join("%d V / %d us: %d" % (k + (len(v),)) for k, v in sorted(by.items())))
    print()
    print(" lag us | scale, shift from the 1500 us shots | measured / predicted at " + ", ".join("%d us" % o for o in PULSES))
    for lag in LAGS:
        sc, sh, ratio = res[lag]
        print("  %4d   |  x %.3f, %+.1f mm                   |  %s" % (lag, sc, sh, "   ".join("%.2f" % ratio[o] for o in PULSES)))
    rng = np.random.default_rng(1)
    B = [fit(shots, G, rng.integers(0, n, n)) for _ in range(a.boot)]
    print()
    print("the lag at which each pulse length comes out right, the scale being the 1500 us shots':")
    for o in PULSES[:-1]:
        l0 = lag_for(res, o)
        lb = np.array([lag_for(b, o) for b in B])
        ok = np.isfinite(lb)
        print("   %4d us: %s us (68 %%: %s; outside the scan in %d of %d resamples)" % (
            o, ("%.0f" % l0) if np.isfinite(l0) else "outside %d-%d" % (LAGS[0], LAGS[-1]),
            ("%.0f-%.0f" % tuple(np.percentile(lb[ok], [16, 84]))) if ok.sum() > 10 else "--", int((~ok).sum()), len(lb)))
    sp = np.array([[b[300][2][o] for o in PULSES] for b in B])
    lo, hi = np.percentile(sp, [16, 84], axis=0)
    print("at lag 300 us (scale %.2f): measured / predicted %s" % (
        res[300][0], ", ".join("%d us %.2f (%.2f-%.2f)" % (o, res[300][2][o], lo[k], hi[k]) for k, o in enumerate(PULSES))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
