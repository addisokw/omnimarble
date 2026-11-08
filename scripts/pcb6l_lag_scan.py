"""Does one magnetisation-lag time constant explain the PCB6L bench?

    uv run python scripts/pcb6l_lag_scan.py [--jobs 12] [--taus 0,1000,3000,6000,10000]

Scans the fire position with simulate_shot(mag_tau_us=tau) at the three bench
conditions and prints peak position, height and (U-rig) width per tau against
the bench: U-rig +8.4 mm / 1112 mm/s / ~8.5 mm wide; kicker 2.5 deg +3.6 /
1079; kicker 4 deg -1.3 / 1055 (docs/PCB6L_TWIN.md).
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
FACE = 22.78
COND = {"urig": (0.0, 0.25), "k25": (2.5, 0.85), "k40": (4.0, 0.92)}
BENCH = {"urig": (8.4, 1112), "k25": (3.6, 1079), "k40": (-1.3, 1055)}


def _init():
    global PROF, SOLVER, simulate_shot
    from simulate_rig_shot import simulate_shot as ss
    from rig_profile import load_profile
    from loop_field_solver import solver_for_profile
    simulate_shot = ss
    PROF = load_profile(ROOT, "vbench_pcb6l")
    SOLVER = solver_for_profile(PROF, {})


def _run(job):
    cond, tau, x = job
    tilt, v = COND[cond]
    if x is None:
        r = simulate_shot(PROF, SOLVER, 5, 0.01, v, on_time_us=10, fire_offset_mm=-20.0, tilt_deg=tilt)
    else:
        r = simulate_shot(PROF, SOLVER, 5, 30.0, v, on_time_us=1500, fire_offset_mm=x,
                          tilt_deg=tilt, mag_tau_us=tau)
    return cond, tau, x, float(r["dv_true_mps"])


def peak(xs, ys):
    i = int(np.argmax(ys))
    if 0 < i < len(xs) - 1:
        a, b, c = np.polyfit(xs[i - 1:i + 2], ys[i - 1:i + 2], 2)
        if a < 0:
            return -b / (2 * a), float(np.polyval([a, b, c], -b / (2 * a)))
    return xs[i], ys[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--taus", default="0,1000,3000,6000,10000")
    a = ap.parse_args()
    taus = [float(t) for t in a.taus.split(",")]
    xs = list(np.arange(-44.0, -5.0, 2.0))
    jobs = [(c, 0.0, None) for c in COND] + [(c, t, x) for c in COND for t in taus for x in xs]
    with Pool(a.jobs, initializer=_init) as pool:
        res = pool.map(_run, jobs, chunksize=1)
    coast = {c: dv for c, t, x, dv in res if x is None}
    out = {}
    for c, t, x, dv in res:
        if x is not None:
            out.setdefault((c, t), []).append((x + FACE, (dv - coast[c]) * 1e3))
    print("tau us  " + "".join("%-30s" % ("%s (bench %+.1f mm, %d)" % (c, *BENCH[c])) for c in COND))
    rows = {}
    for t in taus:
        line = "%6.0f  " % t
        for c in COND:
            pts = sorted(out[(c, t)])
            o = [p[0] for p in pts]; y = [p[1] for p in pts]
            po, py = peak(o, y)
            extra = ""
            if c == "urig":
                yh = np.array(y) / max(y)
                ab = [oo for oo, h in zip(o, yh) if h >= 0.5]
                extra = " w%.0f" % (max(ab) - min(ab))
            line += "%-30s" % ("peak %+5.1f mm %5.0f%s" % (po, py, extra))
            rows.setdefault(str(t), {})[c] = {"peak_mm": round(po, 2), "peak_dv_mm_s": round(py, 1),
                                               "curve": [[round(oo, 2), round(yy, 1)] for oo, yy in pts]}
        print(line)
    (ROOT / "docs" / "pcb6l_lag_scan.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
