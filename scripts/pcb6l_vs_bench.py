"""The twin (simulate_shot, vbench_pcb6l) against every PCB6L bench measurement.

    uv run python scripts/pcb6l_vs_bench.py [--jobs 8]

Scans the fire position at each bench condition and writes
results/pcb6l_vs_bench.json:
  - U-rig, flat, v_in 0.25, 30 V / 1500 us (vbench pcbcoil/BRINGUP.md §10)
  - U-rig voltage sweep at x -13.78 (+9), 700 and 1500 us, 20-50 V (§10)
  - kicker rig, 2.5 deg, v_in 0.85, 30 V, 500-2000 us (vbench logs/map30_b*)
  - kicker rig, 4 deg, v_in 0.92, 30 V / 1500 us (vbench logs/firepos_base*)
Coil dv is the shot's dv_true minus the same run coasting (the slope's loss
cancels, as the bench's paired baseline cancels the track's).
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

FACE = 22.78
JOBS = []
COND = {
    "urig": dict(tilt=0.0, v=0.25, V=30.0, ons=[1500], x=list(range(-30, 1))),
    "k25": dict(tilt=2.5, v=0.85, V=30.0, ons=[500, 1000, 1500, 2000], x=list(range(-32, -3, 2))),
    "k40": dict(tilt=4.0, v=0.92, V=30.0, ons=[1500], x=list(range(-32, -3, 1))),
}
VSWEEP = [(700, V) for V in (20, 25, 30)] + [(1500, V) for V in (20, 25, 30, 33, 36, 39, 50)]


def _init():
    global PROF, SOLVER, simulate_shot
    from simulate_rig_shot import simulate_shot as ss
    from rig_profile import load_profile
    from loop_field_solver import solver_for_profile
    simulate_shot = ss
    PROF = load_profile(ROOT, "vbench_pcb6l")
    SOLVER = solver_for_profile(PROF, {})


def _run(job):
    key, tilt, v, V, on, x = job
    if V == 0:            # coasting baseline: a pulse too small to move the ball
        r = simulate_shot(PROF, SOLVER, 5, 0.01, v, on_time_us=10, fire_offset_mm=-20.0, tilt_deg=tilt)
    else:
        r = simulate_shot(PROF, SOLVER, 5, V, v, on_time_us=on, fire_offset_mm=x, tilt_deg=tilt)
    return key, tilt, v, V, on, x, float(r["dv_true_mps"]), float(r.get("i_peak_model_A") or 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    args = ap.parse_args()
    jobs = []
    for key, c in COND.items():
        jobs.append((key, c["tilt"], c["v"], 0, 0, 0))
        for on in c["ons"]:
            for x in c["x"]:
                jobs.append((key, c["tilt"], c["v"], c["V"], on, float(x)))
    for on, V in VSWEEP:
        jobs.append(("vsweep", 0.0, 0.25, float(V), on, -FACE + 9.0))
    t0 = time.time()
    with Pool(args.jobs, initializer=_init) as pool:
        res = pool.map(_run, jobs, chunksize=1)
    coast = {(k, t, v): dv for k, t, v, V, on, x, dv, ip in res if V == 0}
    coast[("vsweep", 0.0, 0.25)] = coast[("urig", 0.0, 0.25)]
    out = []
    for k, t, v, V, on, x, dv, ip in res:
        if V == 0:
            continue
        out.append(dict(cond=k, tilt=t, v_in=v, V=V, on_us=on, x_mm=x, offset_mm=round(x + FACE, 2),
                        coil_dv_mps=dv - coast[(k, t, v)], i_peak_A=ip))
    path = ROOT / "results" / "pcb6l_vs_bench.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"profile": "vbench_pcb6l", "coast_dv_true_mps": {
        "%s_%g_%g" % key: val for key, val in coast.items()}, "shots": out}, indent=1) + "\n")
    print("%d shots in %.0f s -> %s" % (len(jobs), time.time() - t0, path.relative_to(ROOT)))


if __name__ == "__main__":
    main()
