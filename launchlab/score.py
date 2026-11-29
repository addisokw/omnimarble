#!/usr/bin/env python3
"""launchlab.score -- a shot model against the bench's fire-position sweeps.

    python -m launchlab.score                      # the vbench model, physics as written
    python -m launchlab.score --force-scale 1.35   # ... with the wound coils' fitted scale
    python -m launchlab.score --roll-keep 0.714    # ... if the ball keeps only 5/7

Uses the shot table (launchlab.data.shots): PCB6L, kicker rig, rows whose dv is the coil's own
(a paired baseline already subtracted). For each sweep (one file, one on-time) it takes the
measured dv against fire offset and compares its HEIGHT with the model's: the best offset cell
against the model's best over offset, at the sweep's median entry speed. Height only, because
the fire coordinate of the older files is known to be off by the firmware's timing of the day
(omnimarble docs/PCB6L_TWIN.md); where the peak sits is reported, not scored.

The ratio measured / model is what is unexplained. One number that holds across on-times and
sweeps is a missing constant (a scale, or a slip loss); a ratio that moves with on-time or
voltage is missing physics.
"""
import argparse
import csv
import os
import statistics as st

from . import models
from .data import shots

MIN_CELL = 2          # shots in an offset cell for it to count


def sweeps(table=shots.OUT):
    """{(source, on_us): {offset_mm: [dv...]}, plus the sweep's entry speeds and bank voltage}"""
    out = {}
    for r in csv.DictReader(open(table)):
        if r["coil"] != "pcb6l" or r["rig"] != "kicker" or r["dv_kind"] != "coil" or not r["dv"]:
            continue
        if not r["offset_mm"] or not r["on_us"]:
            continue
        g = out.setdefault((r["source"], int(float(r["on_us"]))), dict(cells={}, v=[], V=float(r["bank_v"])))
        g["cells"].setdefault(float(r["offset_mm"]), []).append(float(r["dv"]))
        if r["v_in"]:
            g["v"].append(float(r["v_in"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-scale", type=float, default=1.0)
    ap.add_argument("--roll-keep", type=float, default=1.0)
    ap.add_argument("--chi", type=float, default=3.0)
    ap.add_argument("--b-sat", type=float, default=1.8)
    a = ap.parse_args()
    if not os.path.exists(shots.OUT):
        shots.build()
    m = models.VbenchPCB6L(force_scale=a.force_scale, roll_keep=a.roll_keep, chi=a.chi, b_sat=a.b_sat)
    print("model: vbench pcbcoil, force_scale %.2f, roll_keep %.3f, chi %.1f, B_sat %.1f T"
          % (a.force_scale, a.roll_keep, a.chi, a.b_sat))
    print("%-34s %5s %5s %6s | %-16s | %-16s | %s" % ("sweep", "on us", "v_in", "cells", "measured peak", "model peak", "meas/model"))
    ratios = {}
    for (src, on), g in sorted(sweeps().items(), key=lambda kv: (kv[0][1], kv[0][0])):
        cells = {o: d for o, d in g["cells"].items() if len(d) >= MIN_CELL}
        if len(cells) < 4 or not g["v"]:
            continue
        o_best = max(cells, key=lambda o: st.mean(cells[o]))
        meas = st.mean(cells[o_best])
        v = st.median(g["v"])
        o_m, d_m = m.peak(g["V"], on, v)
        ratios.setdefault(on, []).append(meas / d_m)
        print("%-34s %5d %5.2f %6d | %+5.1f mm %6.3f  | %+5.1f mm %6.3f  | %.2f" % (
            os.path.basename(src)[:34], on, v, len(cells), o_best, meas, o_m, d_m, meas / d_m))
    print()
    allr = [r for rs in ratios.values() for r in rs]
    for on in sorted(ratios):
        rs = ratios[on]
        print("  %4d us: measured/model %.2f (n %d sweeps, %.2f-%.2f)" % (on, st.mean(rs), len(rs), min(rs), max(rs)))
    if allr:
        print("  all: %.2f +- %.2f (sd over %d sweeps)" % (st.mean(allr), st.pstdev(allr), len(allr)))


if __name__ == "__main__":
    main()
