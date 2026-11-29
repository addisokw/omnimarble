#!/usr/bin/env python3
"""launchlab.knee -- does the single coil flatten above ~40 V? Prediction, then score.

    python -m launchlab.knee predict     # write docs/PREDICTION_KNEE.md + results/launchlab/knee_prediction.json
    python -m launchlab.knee score       # read omnimarble-vbench/logs/knee_<V>v*.csv, compare, verdict

The question (docs/LAUNCHLAB.md, measurement 0): the model's kick keeps growing as ~V^2 up to
55 V; the bench's two high-voltage points (U-rig 50 V, Mk2 53 V) fell well short of it, but both
were taken at ONE fire offset and one of them through a lift hill. If the coil really flattens,
several stages each under the knee can beat one coil; if it does not, the single coil has
headroom and the architecture stays simple.

The measurement: at each bank voltage, a fire-position sweep at 1500 us on a flat run with
station B straight after the coil (host/kneesweep.py in omnimarble-vbench drives it, coil
observer on). The score takes each voltage's best offset cell (mean of its shots, a paired
baseline subtracted by the sweep tool) against the model's best over offset at that voltage and
the sweep's own median entry speed.

Offsets are the firmware's: mm past the coil's entry face (x = -22.78 + offset). The model's
copper edge is 14.12 mm inside that face.

VERDICT, fixed before any data:
  r(V) = measured peak / reading A's peak.   low = mean r over V <= 40;  high = mean r over V >= 50
  NO KNEE   high / low >= 0.85      the single coil scales; the model's shape in V is right
  KNEE      high / low <  0.75      it flattens; multi-stage is on the table, find the mechanism
  between   unclear: repeat the top two voltages with 10 shots a cell
A constant r (whatever its value) is a scale to calibrate, not a knee.
"""
import csv
import glob
import json
import os
import re
import statistics as st
import sys

import numpy as np

from . import design as D

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OUT_JSON = os.path.join(REPO, "results", "launchlab", "knee_prediction.json")
OUT_MD = os.path.join(REPO, "docs", "PREDICTION_KNEE.md")
VOLTS = (30.0, 36.0, 40.0, 45.0, 50.0, 55.0)
V_INS = (0.3, 0.5, 0.7, 0.9, 1.1)
ON_US = 1500.0
EDGE_MM = 22.78 - 0.5 * 14 * 1.2375           # firmware offset of the copper's edge: +14.12
READINGS = {"A": dict(force_scale=1.0, lag_us=350.0),
            "B": dict(force_scale=0.72, lag_us=0.0),
            "C": dict(force_scale=1.16, lag_us=500.0)}
OFFS = np.arange(-18.0, 16.1, 0.5)            # the model's own coordinate


def model_peak(bank_v, v_in, reading, on_us=ON_US):
    k = D.stage_kick(D.Stage(bank_v=bank_v, on_us=on_us), v_in, offsets=OFFS, **READINGS[reading])
    return k["dv"], k["offset_mm"] + EDGE_MM, k["i_pk"]


def predict():
    table = {}
    for V in VOLTS:
        for v in V_INS:
            for tag in READINGS:
                dv, off, ipk = model_peak(V, v, tag)
                table["%g|%g|%s" % (V, v, tag)] = dict(dv=round(dv, 4), offset_mm=round(off, 1), i_pk=round(ipk, 0))
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    json.dump(dict(on_us=ON_US, readings=READINGS, table=table), open(OUT_JSON, "w"), indent=1)
    L = ["# Frozen prediction: the single coil's kick against bank voltage (the knee)", "",
         "Written by `python -m launchlab.knee predict` BEFORE the measurement; do not edit by hand.",
         "PCB6L, 14 boards, 5 cans, 1500 us, best fire offset at each voltage. Coil dv in m/s.",
         "Readings of the open physics (docs/LAUNCHLAB.md): A = lag 350 us, force as written;",
         "B = no lag, force x 0.72; C = lag 500 us, force x 1.16.", ""]
    for v in V_INS:
        L += ["**Entry speed %.1f m/s**" % v, "", "| bank V | A | B | C | best offset (A), mm past the face | I_pk A |", "|---|---|---|---|---|---|"]
        for V in VOLTS:
            a, b, c = (table["%g|%g|%s" % (V, v, t)] for t in "ABC")
            L.append("| %g | %.2f | %.2f | %.2f | %+.1f | %.0f |" % (V, a["dv"], b["dv"], c["dv"], a["offset_mm"], a["i_pk"]))
        L.append("")
    a30, a55 = table["30|0.5|A"]["dv"], table["55|0.5|A"]["dv"]
    L += ["The model has no knee: from 30 to 55 V (energy x 3.4) reading A's kick grows x %.2f at" % (a55 / a30),
          "0.5 m/s. The bench's earlier points: U-rig +9 mm, 0.25 m/s: 1.21 / 2.05 / 2.35 m/s at",
          "30 / 39 / 50 V; Mk2 at 53 V: ~2.4 m/s gain (through the lift hill).", "",
          "Verdict rule (fixed here): r(V) = measured peak / A. low = mean r for V <= 40, high = mean r",
          "for V >= 50. high/low >= 0.85: NO KNEE. high/low < 0.75: KNEE. Between: repeat 50 and 55 V.", ""]
    open(OUT_MD, "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))


def sweeps(vbench):
    """{V: {offset: [dv...]}, v_in list} from logs/knee_<V>v*.csv (host/sweep_firepos.py's layout)."""
    out = {}
    for path in sorted(glob.glob(os.path.join(vbench, "logs", "knee_*v*.csv"))):
        if path.endswith("_rolls.csv"):
            continue
        m = re.search(r"knee_(\d+(?:\.\d+)?)v", os.path.basename(path))
        V = float(m.group(1))
        g = out.setdefault(V, dict(cells={}, v=[]))
        for r in csv.DictReader(open(path)):
            dv = r.get("coil_dv_edge_mm_s") or r.get("coil_dv_mm_s")
            if not dv or not r.get("offset_mm"):
                continue
            g["cells"].setdefault(float(r["offset_mm"]), []).append(float(dv) / 1000.0)
            if r.get("shot_v_in"):
                g["v"].append(float(r["shot_v_in"]))
    return out


def score(vbench=D.VBENCH):
    sw = sweeps(vbench)
    if not sw:
        print("no logs/knee_<V>v*.csv in %s -- run host/kneesweep.py first" % vbench)
        return 1
    print("%5s %5s %6s | %-22s | %-16s | %s" % ("V", "v_in", "cells", "measured peak (sd, n)", "model A (B, C)", "r = meas/A"))
    r = {}
    for V in sorted(sw):
        g = sw[V]
        cells = {o: d for o, d in g["cells"].items() if len(d) >= 2}
        if len(cells) < 3 or not g["v"]:
            print("%5g: too few cells" % V)
            continue
        o = max(cells, key=lambda k: st.mean(cells[k]))
        meas, sd, n = st.mean(cells[o]), st.pstdev(cells[o]), len(cells[o])
        v = st.median(g["v"])
        a, b, c = (model_peak(V, v, t) for t in "ABC")
        edge = o in (min(cells), max(cells))
        r[V] = meas / a[0]
        print("%5g %5.2f %6d | %+5.1f mm %5.2f (%.2f, %d)%s | %+5.1f mm %5.2f (%.2f, %.2f) | %.2f" % (
            V, v, len(cells), o, meas, sd, n, "*" if edge else " ", a[1], a[0], b[0], c[0], r[V]))
    if any(o for o in r):
        print("(* the best cell is at the end of the sweep: the peak may lie outside it -- widen the offsets)")
    low = [x for V, x in r.items() if V <= 40]
    high = [x for V, x in r.items() if V >= 50]
    if low and high:
        q = st.mean(high) / st.mean(low)
        verdict = "NO KNEE" if q >= 0.85 else "KNEE" if q < 0.75 else "UNCLEAR: repeat 50 and 55 V, 10 shots a cell"
        print("\nlow (<= 40 V) r = %.2f, high (>= 50 V) r = %.2f, high/low = %.2f  ->  %s" % (st.mean(low), st.mean(high), q, verdict))
    else:
        print("\nneed sweeps at or below 40 V and at or above 50 V for the verdict")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "predict":
        predict()
    elif cmd == "score":
        sys.exit(score(sys.argv[2] if len(sys.argv) > 2 else D.VBENCH))
    else:
        print(__doc__)
