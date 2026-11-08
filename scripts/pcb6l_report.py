"""Report results/pcb6l_vs_bench.json against the PCB6L bench data.

    uv run python scripts/pcb6l_report.py [--vbench ../omnimarble-vbench]
"""
import argparse
import csv
import glob
import json
import os
import statistics as st
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
URIG_OFF = [0, 3, 6, 9, 12, 15, 18, 21]
URIG_DV = [302, 460, 978, 1103, 799, 490, 83, -7]
VSWEEP = {(700, 20): 244, (700, 25): 377, (700, 30): 590, (1500, 20): 330, (1500, 25): 722,
          (1500, 30): 1211, (1500, 33): 1260, (1500, 36): 1602, (1500, 39): 2050, (1500, 50): 2350}


def cells(vb, pat, key):
    out = {}
    for p in sorted(glob.glob(os.path.join(vb, "logs", pat))):
        for r in csv.DictReader(open(p)):
            v = r.get("coil_dv_edge_mm_s") or r.get("coil_dv_mm_s")
            if v:
                out.setdefault(tuple(float(r[c]) for c in key), []).append(float(v))
    return out


def peak(xs, ys):
    """Parabola through the top three points of a curve."""
    i = int(np.argmax(ys))
    if 0 < i < len(xs) - 1:
        a, b, c = np.polyfit(xs[i - 1:i + 2], ys[i - 1:i + 2], 2)
        if a < 0:
            xv = -b / (2 * a)
            return xv, np.polyval([a, b, c], xv)
    return xs[i], ys[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vbench", default=str(ROOT.parent / "omnimarble-vbench"))
    a = ap.parse_args()
    d = json.loads((ROOT / "results" / "pcb6l_vs_bench.json").read_text())
    S = d["shots"]

    def curve(cond, on):
        pts = sorted((s["offset_mm"], s["coil_dv_mps"] * 1e3) for s in S if s["cond"] == cond and s["on_us"] == on)
        return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])

    print("TWIN (simulate_shot, vbench_pcb6l, no force scale) vs BENCH; coil dv mm/s, offset mm past the entry face\n")
    x, y = curve("urig", 1500)
    xp, yp = peak(list(x), list(y))
    bx, by = peak(URIG_OFF, URIG_DV)
    print("U-rig 30 V / 1500 us, v 0.25:  twin peak %+.1f mm %.0f | bench peak %+.1f mm %.0f | ratio %.2f, shift %+.1f mm"
          % (xp, yp, bx, by, by / yp, bx - xp))
    print("  offset  " + " ".join("%6d" % o for o in URIG_OFF))
    print("  bench   " + " ".join("%6d" % v for v in URIG_DV))
    print("  twin    " + " ".join("%6.0f" % np.interp(o, x, y) for o in URIG_OFF))
    yh = y / y.max()
    above = x[yh >= 0.5]
    print("  twin width at half height %.1f mm (bench ~8.5)" % (above.max() - above.min()))

    print("\nU-rig voltage sweep at +9, v 0.25: bench / twin")
    for (on, V), me in VSWEEP.items():
        tw = [s["coil_dv_mps"] * 1e3 for s in S if s["cond"] == "vsweep" and s["on_us"] == on and s["V"] == V][0]
        print("  %4d us %2d V: %5d / %5.0f  (%.2f)" % (on, V, me, tw, me / tw))

    c = cells(a.vbench, "map30_b*.csv", ("offset_mm", "on_us"))
    print("\nkicker 2.5 deg, v 0.85, 30 V: peaks, bench vs twin")
    for on in (500, 1000, 1500, 2000):
        x, y = curve("k25", on)
        xp, yp = peak(list(x), list(y))
        offs = sorted({k[0] for k in c if k[1] == on})
        bx, by = peak(offs, [st.mean(c[(o, on)]) for o in offs])
        print("  %4d us: twin %+.1f mm %.0f | bench %+.1f mm %.0f | ratio %.2f, shift %+.1f mm"
              % (on, xp, yp, bx, by, by / yp, bx - xp))

    c = cells(a.vbench, "firepos_base*.csv", ("offset_mm",))
    x, y = curve("k40", 1500)
    xp, yp = peak(list(x), list(y))
    offs = sorted(k[0] for k in c)
    bx, by = peak(offs, [st.mean(c[(o,)]) for o in offs])
    print("\nkicker 4 deg base, v 0.92, 30 V / 1500 us: twin %+.1f mm %.0f | bench %+.1f mm %.0f | ratio %.2f, shift %+.1f mm"
          % (xp, yp, bx, by, by / yp, bx - xp))


if __name__ == "__main__":
    main()
