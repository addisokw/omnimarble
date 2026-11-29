#!/usr/bin/env python3
"""launchlab.calibrate -- fit what the shot model leaves open, shot by shot, with error bars.

    python -m launchlab.calibrate              # fit, print, write results/launchlab/calibration.json
    python -m launchlab.calibrate --boot 200   # more bootstrap draws

Data: every PCB6L kicker shot whose dv is the coil's own (launchlab.data.shots, dv_kind "coil":
fire-position sweeps with a paired baseline), 30 V, 500-2000 us.

Model: VbenchPCB6L, the physics as written (no fitted force scale), on a precomputed grid
dv(on_us, v_in, offset, k) so the fit is fast. Fitted:

  k[on_us]   force scale, one per on-time. One number for all on-times would be a missing
             constant; a k that moves with on-time is missing time-dependent physics
             (magnetisation lag, eddy currents, the freewheel tail).
  d[source]  a fire-position shift per log file: the firmware's timing changed between files
             (omnimarble docs/PCB6L_TWIN.md), so each file's coordinate is its own. A nuisance.

k here is "force scale x the share of the kick the ball keeps" -- the bench's dv cannot tell a
weaker force from a ball that slides (5/7); that needs the slip measurement.

Loss: Huber on dv residuals (shots that missed a channel are outliers, not information).
Uncertainty: bootstrap over log files (the files disagree with each other more than shots within
a file do, so resampling shots would understate it).
"""
import argparse
import csv
import json
import os
import statistics as st

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import least_squares

from . import models
from .data import shots

OUT = os.path.join(os.path.dirname(shots.OUT), "calibration.json")
GRID = os.path.join(os.path.dirname(shots.OUT), "vbench_pcb6l_grid.npz")
ONS = (500, 1000, 1500, 2000)
V_GRID = np.arange(0.5, 1.61, 0.1)
O_GRID = np.arange(-24.0, 44.1, 1.0)
K_GRID = np.array([0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.7])
HUBER = 0.08          # m/s


def grid(bank_v=30.0):
    if os.path.exists(GRID):
        z = np.load(GRID)
        if float(z["bank_v"]) == bank_v and z["dv"].shape == (len(ONS), len(V_GRID), len(O_GRID), len(K_GRID)):
            return z["dv"]
    dv = np.zeros((len(ONS), len(V_GRID), len(O_GRID), len(K_GRID)))
    for l, k in enumerate(K_GRID):
        m = models.VbenchPCB6L(force_scale=float(k))
        for i, on in enumerate(ONS):
            for j, v in enumerate(V_GRID):
                dv[i, j, :, l] = m.dv(bank_v, on, v, O_GRID)
    os.makedirs(os.path.dirname(GRID), exist_ok=True)
    np.savez(GRID, dv=dv, bank_v=bank_v)
    return dv


def load():
    rows = []
    for r in csv.DictReader(open(shots.OUT)):
        if r["coil"] != "pcb6l" or r["rig"] != "kicker" or r["dv_kind"] != "coil":
            continue
        if not (r["dv"] and r["offset_mm"] and r["on_us"] and r["v_in"]):
            continue
        on = int(float(r["on_us"]))
        v = float(r["v_in"])
        if on not in ONS or not (V_GRID[0] <= v <= V_GRID[-1]):
            continue
        rows.append((r["source"], on, v, float(r["offset_mm"]), float(r["dv"])))
    return rows


def fit(rows, interp, sources):
    si = {s: i for i, s in enumerate(sources)}
    on_i = np.array([ONS.index(r[1]) for r in rows])
    src_i = np.array([si[r[0]] for r in rows])
    v = np.array([r[2] for r in rows]); off = np.array([r[3] for r in rows]); y = np.array([r[4] for r in rows])
    nk = len(ONS)

    def resid(p):
        k = np.clip(p[:nk][on_i], K_GRID[0], K_GRID[-1])
        o = np.clip(off + p[nk:][src_i], O_GRID[0], O_GRID[-1])
        out = np.empty(len(y))
        for i in range(nk):
            sel = on_i == i
            if sel.any():
                out[sel] = interp[i](np.c_[v[sel], o[sel], k[sel]]) - y[sel]
        return out
    p0 = np.r_[np.ones(nk), np.full(len(sources), 8.0)]
    r = least_squares(resid, p0, loss="huber", f_scale=HUBER,
                      bounds=(np.r_[np.full(nk, K_GRID[0]), np.full(len(sources), -5.0)],
                              np.r_[np.full(nk, K_GRID[-1]), np.full(len(sources), 25.0)]))
    res = resid(r.x)
    return r.x[:nk], r.x[nk:], res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=60)
    a = ap.parse_args()
    if not os.path.exists(shots.OUT):
        shots.build()
    dv = grid()
    interp = [RegularGridInterpolator((V_GRID, O_GRID, K_GRID), dv[i]) for i in range(len(ONS))]
    rows = load()
    sources = sorted({r[0] for r in rows})
    k, d, res = fit(rows, interp, sources)
    rng = np.random.default_rng(0)
    kb = []
    for _ in range(a.boot):
        pick = rng.choice(len(sources), len(sources))
        sub, names = [], []
        for n, j in enumerate(pick):
            tag = "%s#%d" % (sources[j], n)
            names.append(tag)
            sub += [(tag,) + r[1:] for r in rows if r[0] == sources[j]]
        kk, _, _ = fit(sub, interp, names)
        have = {r[1] for r in sub}
        kb.append([kk[i] if on in have else np.nan for i, on in enumerate(ONS)])
    kb = np.array(kb)
    print("%d shots in %d files; Huber scale %.2f m/s" % (len(rows), len(sources), HUBER))
    print("force scale x share kept, by on-time (16-84%% over files):")
    out = {"n_shots": len(rows), "k": {}, "shift_mm": {}, "resid_rms_mps": float(np.sqrt(np.mean(res ** 2)))}
    for i, on in enumerate(ONS):
        n = sum(1 for r in rows if r[1] == on)
        lo, hi = np.nanpercentile(kb[:, i], [16, 84])
        print("  %4d us: k = %.2f  (%.2f-%.2f)   n %d" % (on, k[i], lo, hi, n))
        out["k"][str(on)] = {"fit": float(k[i]), "p16": float(lo), "p84": float(hi), "n": n}
    print("fire-position shift per file (model's coordinate minus the file's), mm:")
    for s, x in sorted(zip(sources, d), key=lambda t: t[1]):
        n = sum(1 for r in rows if r[0] == s)
        print("  %-36s %+5.1f   n %d" % (os.path.basename(s), x, n))
        out["shift_mm"][os.path.basename(s)] = float(x)
    r_abs = np.abs(res)
    print("residuals: rms %.3f m/s, median |r| %.3f, %d%% within 0.10 m/s"
          % (out["resid_rms_mps"], float(np.median(r_abs)), 100 * np.mean(r_abs < 0.10)))
    json.dump(out, open(OUT, "w"), indent=1)
    print("wrote %s" % os.path.relpath(OUT, models.REPO))


if __name__ == "__main__":
    main()
