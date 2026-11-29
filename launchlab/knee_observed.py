#!/usr/bin/env python3
"""launchlab.knee_observed -- the knee sweep by where each shot REALLY fired.

    python -m launchlab.knee_observed [--since "sha 4240fc8e341b"] [--reading A]

`launchlab.knee score` is the pre-registered comparison: each voltage's best nominal-offset
cell against the model's peak. On the kicker rig that cell mean is smeared: at one nominal
offset the gate opened anywhere over ~15 mm of ball position (a kicked ball decelerating at
~4 m/s2), so cells mix shots from the peak with shots from the flanks.

The coil observer measured where the ball's centre was at the gate on every shot (COILOBS lines
in omnimarble-vbench/logs/console.log). This reads those lines -- shots and the unfired rolls
between them -- and fits, shot by shot:

    coil dv_i = r[V_i] x model(V_i, x_i + s)

coil dv is the shot's dv less the unfired rolls' dv at the same speed (a line in v_last);
model is launchlab.design at the bank voltage actually read before each shot; r[V] is one
scale per voltage; s is one position shift for the whole run. Huber loss, bootstrap over shots.
Shots that never reached station B (fired late, braked) have no dv and are counted, not fitted.

THE POSITION DEPENDS ON ONE ASSUMPTION: how hard the ball is still decelerating between the
sense coils and the gate (~38 ms). The firmware's observer carries station A's own fitted
deceleration on (-4.5 m/s2 for a kicked, skidding ball); `--decel -0.7` carries gravity plus
rolling drag instead (what the 2026-11-10 analysis settled on for the run past A). The fitted
shift is +6.4 mm under the first and +0.8 mm under the second, and the shots that were braked
sit at x = -17..+2 under the first (before the coil's centre: not possible for a symmetric
coil) and -1..+25 under the second. Height and the knee verdict do not depend on it.

This analysis was written AFTER seeing the data (2026-11-29). The knee verdict it prints uses
the rule frozen beforehand (high/low >= 0.85 no knee, < 0.75 knee) on r[V].
"""
import argparse
import os
import re

import numpy as np
from scipy.optimize import least_squares

from . import design as D, knee

VS = (30, 36, 40, 45, 50, 55)
RE_BANK = re.compile(r"bank (?:pre-fire|at roll):\s*([\d.]+) V")


def num(x):
    try:
        return float(x)
    except ValueError:
        return None


def load(vbench, since):
    lines = open(os.path.join(vbench, "logs", "console.log"), encoding="utf-8", errors="replace").read().splitlines()
    start = max((i for i, ln in enumerate(lines) if since in ln), default=0)
    rows, bank = [], None
    for ln in lines[start:]:
        m = RE_BANK.search(ln)
        if m:
            bank = float(m.group(1))
            continue
        k = ln.find("COILOBS|")
        if k >= 0:
            f = ln[k:].strip().split("|")
            rows.append(dict(trig=f[2], v_last=num(f[4]), acc=num(f[5]), v_coil=num(f[6]), x=num(f[7]),
                             dv=num(f[13]), t0=num(f[15]), t1=num(f[16]), bank=bank))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vbench", default=D.VBENCH)
    ap.add_argument("--since", default="sha 4240fc8e341b", help="text of the console line the run starts after")
    ap.add_argument("--reading", default="A", choices=sorted(knee.READINGS))
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--decel", type=float, default=None,
                    help="deceleration (m/s2, negative) from the sense coils to the gate; default: station A's "
                         "own fitted value per shot, as the firmware's observer assumes")
    ap.add_argument("--ch1-mm", type=float, default=26.6, help="CH1 from the launch coil's face (config.LDC_COIL_X_MM[1])")
    a = ap.parse_args()
    rows = load(a.vbench, a.since)
    if a.decel is not None:
        # re-place every pass from its own coil timings under the given deceleration
        x1 = -(22.78 + a.ch1_mm)
        for r in rows:
            if r["t0"] is not None and r["t1"] is not None and r["v_coil"] is not None:
                dt01, dt = (r["t1"] - r["t0"]) * 1e-6, -r["t1"] * 1e-6
                r["x"] = x1 + ((r["v_coil"] + a.decel * dt01 / 2) * dt + 0.5 * a.decel * dt * dt) * 1000.0
        print("ball carried from the sense coils to the gate at %+.1f m/s2" % a.decel)
    else:
        print("ball carried from the sense coils to the gate at station A's fitted deceleration (per shot)")
    rolls = [r for r in rows if r["trig"] == "roll" and r["dv"] is not None and r["v_last"] is not None]
    shots = [r for r in rows if r["trig"] != "roll" and r["bank"] and r["x"] is not None]
    if len(rolls) < 5 or len(shots) < 20:
        print("too little data after %r: %d rolls, %d shots" % (a.since, len(rolls), len(shots)))
        return 1
    base = np.polyfit([r["v_last"] for r in rolls], [r["dv"] for r in rolls], 1)
    sd = float(np.std([r["dv"] - np.polyval(base, r["v_last"]) for r in rolls]))
    print("%d shots, %d unfired rolls. Baseline: dv = %.3f %+.3f x v_last (sd %.3f m/s)" % (len(shots), len(rolls), base[1], base[0], sd))
    for r in shots:
        r["V"] = min(VS, key=lambda V: abs(V - r["bank"]))
    lost = [r for r in shots if r["dv"] is None]
    print("no exit speed (braked or pushed back): %d shots; their gate positions x: %.0f..%.0f mm, median %.0f"
          % (len(lost), min(r["x"] for r in lost), max(r["x"] for r in lost), np.median([r["x"] for r in lost])) if lost else "every shot reached B")
    fit = [r for r in shots if r["dv"] is not None]
    v_med = float(np.median([r["v_coil"] for r in fit]))
    og = np.arange(-30.0, 24.1, 0.5)                      # model offsets, mm past the copper's edge
    edge = 0.5 * 14 * 1.2375                              # the copper's edge is this far from the centre
    grid = {}
    for V in VS:
        vb = [r["bank"] for r in fit if r["V"] == V]
        if vb:
            st = D.Stage(bank_v=float(np.mean(vb)), on_us=1500.0)
            grid[V] = np.array([D.stage_kick(st, v_med, offsets=[o], **knee.READINGS[a.reading])["dv"] for o in og])
    vs = [V for V in VS if V in grid]
    Vi = np.array([vs.index(r["V"]) for r in fit])
    x = np.array([r["x"] for r in fit])
    y = np.array([r["dv"] - np.polyval(base, r["v_last"]) for r in fit])

    def model(p):
        out = np.empty(len(x))
        for i, V in enumerate(vs):
            m = Vi == i
            out[m] = p[1 + i] * np.interp(x[m] + edge + p[0], og, grid[V])
        return out
    lo_b, hi_b = np.r_[-10, np.full(len(vs), 0.2)], np.r_[20, np.full(len(vs), 2.5)]

    def solve(idx, p0):
        return least_squares(lambda p: (model(p) - y)[idx], p0, loss="huber", f_scale=0.3, bounds=(lo_b, hi_b)).x
    p = solve(np.arange(len(x)), np.r_[5.0, np.ones(len(vs))])
    rng = np.random.default_rng(1)
    B = np.array([solve(rng.integers(0, len(x), len(x)), p) for _ in range(a.boot)])
    lo, hi = np.percentile(B, [16, 84], axis=0)
    res = model(p) - y
    print("reading %s, ball at %.2f m/s between the sense coils" % (a.reading, v_med))
    print("position: the bench's curve sits %.1f mm (%.1f-%.1f) further from the coil's centre than the model's"
          % (p[0], lo[0], hi[0]))
    x_pk = og[int(np.argmax(grid[vs[0]]))] - edge - p[0]
    print("          best gate position x = %.1f mm (fire offset %+.1f mm past the face)" % (x_pk, x_pk + 22.78))
    print("%5s %4s | %-22s | %s" % ("V", "n", "r = measured / model", "peak: model -> bench, m/s"))
    for i, V in enumerate(vs):
        print("%5d %4d | %.2f  (%.2f-%.2f)       | %.2f -> %.2f" % (V, int((Vi == i).sum()), p[1 + i], lo[1 + i], hi[1 + i], grid[V].max(), p[1 + i] * grid[V].max()))
    print("residual: rms %.2f m/s, median |r| %.2f" % (float(np.sqrt(np.mean(res ** 2))), float(np.median(np.abs(res)))))
    il = [1 + i for i, V in enumerate(vs) if V <= 40]
    ih = [1 + i for i, V in enumerate(vs) if V >= 50]
    if il and ih:
        q = p[ih].mean() / p[il].mean()
        qb = B[:, ih].mean(1) / B[:, il].mean(1)
        ql, qh = np.percentile(qb, [16, 84])
        verdict = "NO KNEE" if q >= 0.85 else "KNEE" if q < 0.75 else "UNCLEAR"
        print("high (>= 50 V) / low (<= 40 V) = %.2f (%.2f-%.2f)  ->  %s by the frozen rule" % (q, ql, qh, verdict))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
