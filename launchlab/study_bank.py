#!/usr/bin/env python3
"""launchlab.study_bank -- which capacitors make the smallest bank that does the job.

    python -m launchlab.study_bank                 the requirement: capacitance against voltage and loss
    python -m launchlab.study_bank --catalog FILE  ... and real parts ranked (CSV, see load())

The job: the existing coil (14 boards in parallel), a ball arriving at 0.8 m/s and leaving at a
target speed, the model as calibrated on the bench with the liner in (force x 1.43, lag 300 us,
kick x 0.89), the best fire position and the best on-time up to 6 ms.

A capacitor in a pulse is not its label. The bench's can is labelled 2200 uF / 63 V; it measures
1909 uF and 48 mohm at 100 Hz, and the pulse fits 1674 uF and 62 mohm (design.py). So for a
catalogue part, with nothing measured:

    pulse capacitance = label x PULSE_C          (0.76, the bench can's ratio)
    pulse ESR         = ESR at 120 Hz x TYP x PULSE_R
                        ESR at 120 Hz = tan delta / (2 pi 120 C_label), the data sheet's MAXIMUM
                        TYP = 0.8: the bench can measured 48 mohm where a 0.10 maximum gives 60
                        PULSE_R = 1.3 (design.py's rule for the pulse's frequency)

Those three factors are the bench can's, applied to every part alike: they move all the answers
together and leave the ranking to the data-sheet figures. Nothing replaces measuring a candidate
at 500 Hz - 1 kHz (docs/REV_B_NOTES.md B-5).
"""
import argparse
import csv
import math
import re
from dataclasses import replace
from functools import lru_cache

from . import design as D

FS, LAG, KS = 1.43, 300.0, 0.89
ONS = (1500.0, 2000.0, 3000.0, 4000.0, 6000.0)
V_IN = 0.8
PULSE_C, TYP, PULSE_R = 0.76, 0.8, 1.3
DERATE = 0.8                       # a bank is run at no more than this fraction of its cans' rating
V_MAX = 48.0                       # docs/V2_DRIVER_SPEC.md
GAP = 2.0                          # mm between cans on a carrier


@lru_cache(maxsize=None)
def kick(volts, c_mf, esr_mohm):
    """(kick m/s, on-time us, peak A, bank J used) for a bank of c_mf (pulse) and esr_mohm (pulse)."""
    keep = D.CAN_F, D.CAN_ESR
    D.CAN_F, D.CAN_ESR = c_mf * 1e-3, esr_mohm * 1e-3
    try:
        rows = [(on, D.stage_kick(D.Stage(bank_v=volts, cans=1, on_us=on), V_IN, FS, LAG)) for on in ONS]
    finally:
        D.CAN_F, D.CAN_ESR = keep
    top = max(k["dv"] for _, k in rows)
    on, k = next((on, k) for on, k in rows if k["dv"] >= 0.98 * top)
    return k["dv"] * KS, on, k["i_pk"], k["e_bank"]


GRID_C = (2.0, 3.0, 4.5, 6.5, 9.0, 12.0, 16.0, 22.0, 30.0, 42.0, 60.0, 85.0, 120.0)      # mF in the pulse
GRID_R = (1.0, 3.0, 6.0, 10.0, 16.0, 25.0, 40.0, 60.0, 90.0)                               # mohm in the pulse
_grid = {}


def fast_kick(volts, c_mf, esr_mohm):
    """kick() read off a grid for this voltage (built on first use), so that ranking a catalogue
    costs a hundred model runs a voltage and not thousands. Linear in log C and in ESR."""
    if volts not in _grid:
        print("  ... building the kick grid for %.0f V" % volts, flush=True)
        _grid[volts] = [[kick(volts, c, r)[0] for r in GRID_R] for c in GRID_C]
    g = _grid[volts]
    x = min(max(math.log(c_mf), math.log(GRID_C[0])), math.log(GRID_C[-1]))
    i = max(j for j in range(len(GRID_C) - 1) if math.log(GRID_C[j]) <= x)
    fx = (x - math.log(GRID_C[i])) / (math.log(GRID_C[i + 1]) - math.log(GRID_C[i]))
    y = min(max(esr_mohm, GRID_R[0]), GRID_R[-1])
    k = max(j for j in range(len(GRID_R) - 1) if GRID_R[j] <= y)
    fy = (y - GRID_R[k]) / (GRID_R[k + 1] - GRID_R[k])
    return ((1 - fx) * (1 - fy) * g[i][k] + fx * (1 - fy) * g[i + 1][k]
            + (1 - fx) * fy * g[i][k + 1] + fx * fy * g[i + 1][k + 1])


def need_c(volts, v_out, k_mohm_mf, lo=1.0, hi=400.0):
    """Pulse capacitance (mF) that takes the ball to v_out, for cans whose ESR x C is k_mohm_mf."""
    dv = v_out - V_IN
    if kick(volts, hi, round(k_mohm_mf / hi, 3))[0] < dv:
        return None
    for _ in range(12):
        m = math.sqrt(lo * hi)
        if kick(volts, round(m, 2), round(k_mohm_mf / m, 3))[0] >= dv:
            hi = m
        else:
            lo = m
    return hi


def requirement():
    print("Pulse capacitance needed (mF) and the energy it stores (J), ball 0.8 m/s -> target")
    print("k = the cans' ESR x C in the pulse: 104 mohm.mF is the bench's can; 200 and 350 are lossier grades")
    for v_out in (3.0, 4.0, 5.0):
        print("\n  to %.0f m/s" % v_out)
        print("  %6s | %-18s | %-18s | %-18s" % ("bank V", "k = 104", "k = 200", "k = 350"))
        for v in (24, 28, 32, 36, 40, 44, 48, 52, 55):
            cells = []
            for k in (104.0, 200.0, 350.0):
                c = need_c(float(v), v_out, k)
                cells.append("%6.1f mF  %5.1f J" % (c, 0.5 * c * 1e-3 * v * v / PULSE_C) if c else "   not reachable  ")
            print("  %6d | %-18s | %-18s | %-18s" % (v, *cells))
    print("\n  (J is the energy at the label capacitance, i.e. what the cans are bought by)")


def load(path):
    """maker,series,part_number,type,rated_V,cap_uF,diameter_mm,length_mm,pin_pitch_mm,tan_delta_max,
    ESR_mohm,ESR_freq_Hz,ripple_A_rms,ripple_freq_Hz,price_usd_qty10,price_source,lcsc_part_number,notes"""
    parts = []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        def num(key):
            try:
                return float(str(r.get(key, "")).strip())
            except ValueError:
                return None
        c, v, d, length = num("cap_uF"), num("rated_V"), num("diameter_mm"), num("length_mm")
        if not (c and v and d and length):
            continue
        td, esr, ef = num("tan_delta_max"), num("ESR_mohm"), num("ESR_freq_Hz")
        if esr and ef and ef <= 1000:                   # the part's own figure, where the sheet gives one
            esr120, src = esr, "ESR at %d Hz" % ef
        elif td:
            esr120 = td / (2 * math.pi * 120 * c * 1e-6) * 1e3
            src = "tan d %.2f" % td
        else:
            continue                                    # a 100 kHz impedance says nothing about the pulse
        m = re.search(r"s=(\d+)", r.get("notes", ""))
        parts.append(dict(name="%s %s" % (r["maker"].strip(), r["part_number"].strip() or r["series"].strip()),
                          type=r["type"].strip(), v=v, c=c, d=d, l=length, esr120=esr120, src=src,
                          price=num("price_usd_qty10"), lcsc=r.get("lcsc_part_number", "").strip(),
                          stock=int(m.group(1)) if m else None))
    return parts


def rank(parts, v_out, n_max=40):
    out = []
    for p in parts:
        v_op = min(V_MAX, DERATE * p["v"])
        c1, r1 = p["c"] * 1e-3 * PULSE_C, p["esr120"] * TYP * PULSE_R
        ok = lambda n: fast_kick(float(v_op), n * c1, r1 / n) >= v_out - V_IN
        if not ok(n_max):
            continue
        lo, hi = 1, n_max
        while lo < hi:
            mid = (lo + hi) // 2
            if ok(mid):
                hi = mid
            else:
                lo = mid + 1
        for n in (lo,):
            on = ipk = 0.0
            if True:
                out.append(dict(p, n=n, v_op=v_op, on=on, ipk=ipk, esr=r1 / n,
                                area=n * (p["d"] + GAP) ** 2 / 100.0, vol=n * math.pi * p["d"] ** 2 / 4 * p["l"] / 1000.0,
                                cost=(n * p["price"]) if p["price"] else None,
                                joule=0.5 * n * p["c"] * 1e-6 * v_op ** 2))
                break
    return out


def show(rows, title, key, top=12):
    print("\n" + title)
    print("  %-34s %-7s %3s %5s %6s %7s %5s %6s %6s %7s %6s %s" % ("part", "type", "n", "V op", "uF ea", "d x l", "cm2", "cm3", "mohm", "$", "stock", "loss from"))
    for r in sorted(rows, key=key)[:top]:
        print("  %-34s %-7s %3d %5.0f %6.0f %3.0fx%-3.0f %5.1f %6.1f %6.1f %7s %6s %s"
              % (r["name"][:34], r["type"], r["n"], r["v_op"], r["c"], r["d"], r["l"], r["area"], r["vol"], r["esr"],
                 ("%.2f" % r["cost"]) if r["cost"] else "nc", r["stock"] if r["stock"] is not None else "?", r["src"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog")
    a = ap.parse_args()
    if not a.catalog:
        requirement()
        return
    parts = load(a.catalog)
    print("%d parts with a usable loss figure" % len(parts))
    for v_out in (3.0, 4.0, 5.0):
        rows = rank(parts, v_out)
        show(rows, "Ball to %.0f m/s: smallest footprint" % v_out, lambda r: (r["area"], r["vol"]))
        show(rows, "Ball to %.0f m/s: smallest volume" % v_out, lambda r: r["vol"], top=6)
        stocked = [r for r in rows if r["cost"] and r["stock"]]
        if stocked:
            show(stocked, "Ball to %.0f m/s: smallest footprint among parts IN STOCK at LCSC" % v_out, lambda r: (r["area"], r["vol"]), top=8)
            show(stocked, "Ball to %.0f m/s: cheapest among parts IN STOCK at LCSC" % v_out, lambda r: r["cost"], top=6)
        base = [r for r in rows if "bench can" in r["name"]]
        if base:
            show(base, "Ball to %.0f m/s: the bench's own can, for comparison" % v_out, lambda r: 0, top=1)


if __name__ == "__main__":
    main()
