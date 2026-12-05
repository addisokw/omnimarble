#!/usr/bin/env python3
"""launchlab.reliability -- how often a launch lands within tolerance, from measured scatter.

    python -m launchlab.reliability                 # the bench's cases, and what the spec asks
    python -m launchlab.reliability --volts 40 --offset 14 --pos-sd 0.3 --kick-sd 0.02

The spec (launchlab/spec.yaml) asks for the exit speed within +-5 % on 99.5 % of launches. This
turns that into the two things the bench can measure, and back:

  position   where the ball is when the gate opens (mm, 1 sigma, and any bias): the trigger
  kick       what the same pulse at the same position gives, launch to launch (fraction,
             1 sigma): the ball (skid, bounce, what the bore takes), not the electronics --
             the bank's drop repeats to 0.2 % (vbench, 2026-11-29)

A launch is: entry speed drawn, fire position drawn about the aim, the model's kick there
(launchlab.design: the coil, the pulse, the lag), times a drawn kick factor, plus the entry
speed. Bank voltage scatter moves the kick as V^2. "Compensated" means the pulse was chosen from
the measured entry speed, so entry scatter does not reach the exit; "open" means it does.

Measured inputs (omnimarble docs/LAUNCHLAB.md, findings 12-16):
  station A timing, kicked ball      position sd 2.1 mm, 1 mm early     kick sd 17 %
  second-sense-coil trigger, rolling position sd <= 1 mm                 kick sd ~1.5 % (30 V), <= 5 % (40 V)
  bore-board level trigger           position sd ~0.3 mm (desk test; no hardware yet)
"""
import argparse

import numpy as np

from . import design as D

EDGE_MM = 22.78 - 0.5 * 14 * 1.2375        # firmware offset of the model's copper edge: +14.12
LAG_US, FORCE_SCALE = 300.0, 1.0           # the kicker session's calibration (finding 12)
OFFS = np.arange(-4.0, 30.1, 0.5)          # firmware offsets, mm past the entry face


def kick_curve(volts, on_us, v_in):
    """dv (m/s) against firmware fire offset for a ball at v_in."""
    st = D.Stage(bank_v=float(volts), on_us=float(on_us))
    return np.array([D.stage_kick(st, v_in, offsets=[o - EDGE_MM], force_scale=FORCE_SCALE, lag_us=LAG_US)["dv"]
                     for o in OFFS])


class Launcher:
    def __init__(self, volts, on_us, v_in, v_span=0.3):
        self.volts, self.on_us, self.v_in = volts, on_us, v_in
        self.vs = np.array([max(0.1, v_in - v_span), v_in, v_in + v_span])
        self.curves = np.array([kick_curve(volts, on_us, v) for v in self.vs])
        self.peak_off = float(OFFS[int(np.argmax(self.curves[1]))])
        self.peak = float(self.curves[1].max())

    def kick(self, off, v):
        """dv at offsets `off` for balls at `v` (arrays): linear in v between three curves."""
        out = np.empty(len(off))
        k = np.clip(np.searchsorted(self.vs, v) - 1, 0, 1)
        for j in (0, 1):
            m = k == j
            if m.any():
                a = np.interp(off[m], OFFS, self.curves[j])
                b = np.interp(off[m], OFFS, self.curves[j + 1])
                w = (v[m] - self.vs[j]) / (self.vs[j + 1] - self.vs[j])
                out[m] = a + (b - a) * w
        return out

    def run(self, aim, pos_sd, kick_sd, pos_bias=0.0, v_sd=0.0, volt_sd=0.001, n=20000, seed=1, compensated=True):
        rng = np.random.default_rng(seed)
        v = np.clip(self.v_in + v_sd * rng.standard_normal(n), 0.05, None)
        off = aim + pos_bias + pos_sd * rng.standard_normal(n)
        dv = self.kick(off, v) * (1 + kick_sd * rng.standard_normal(n)) * (1 + volt_sd * rng.standard_normal(n)) ** 2
        out = (self.v_in if compensated else v) + dv
        # tolerance about the MEDIAN launch: the commanded speed is whatever the setting gives,
        # calibrated; what the spec is about is how far a launch can fall from it
        ref = float(np.median(out))
        r = out / ref - 1
        return dict(ref=ref, median=float(np.median(out)), sd=float(np.std(out) / ref),
                    in5=float(np.mean(np.abs(r) <= 0.05)), in10=float(np.mean(np.abs(r) <= 0.10)),
                    back=float(np.mean(dv <= 0)), p005=float(np.percentile(out, 0.5)))


def need(L, aim, target=0.995, tol=0.05, **kw):
    """The largest kick scatter that still meets the spec at each position scatter."""
    rows = []
    for ps in (0.2, 0.5, 1.0, 1.5, 2.0):
        lo, hi = 0.0, 0.05
        for _ in range(12):
            mid = (lo + hi) / 2
            r = L.run(aim, ps, mid, **kw)
            if r["in5"] >= target:
                lo = mid
            else:
                hi = mid
        rows.append((ps, lo if L.run(aim, ps, 0.0, **kw)["in5"] >= target else None))
    return rows


def show(name, L, aim, **kw):
    r = L.run(aim, **kw)
    print("%-46s %5.2f m/s  spread %4.1f %%  within 5 %%: %5.1f %%  10 %%: %5.1f %%  thrown back: %4.2f %%  worst 0.5 %%: %.2f"
          % (name, r["ref"], 100 * r["sd"], 100 * r["in5"], 100 * r["in10"], 100 * r["back"], r["p005"]))
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--volts", type=float)
    ap.add_argument("--on-us", type=float, default=1500.0)
    ap.add_argument("--v-in", type=float, default=0.4)
    ap.add_argument("--offset", type=float, help="aim, mm past the entry face (default: the peak)")
    ap.add_argument("--pos-sd", type=float, default=0.3)
    ap.add_argument("--pos-bias", type=float, default=0.0)
    ap.add_argument("--kick-sd", type=float, default=0.02)
    ap.add_argument("--v-sd", type=float, default=0.0)
    a = ap.parse_args()
    if a.volts:
        L = Launcher(a.volts, a.on_us, a.v_in)
        aim = a.offset if a.offset is not None else L.peak_off
        print("%.0f V, %.0f us, ball in at %.2f m/s: peak kick %.2f m/s at %+.1f mm; aiming at %+.1f"
              % (a.volts, a.on_us, a.v_in, L.peak, L.peak_off, aim))
        show("as given", L, aim, pos_sd=a.pos_sd, kick_sd=a.kick_sd, pos_bias=a.pos_bias, v_sd=a.v_sd,
             compensated=a.v_sd == 0)
        return 0

    print("model: lag %.0f us, force x %.2f (kicker session). Exit speed = entry + kick; 20000 launches a row.\n"
          % (LAG_US, FORCE_SCALE))
    print("1. THE BENCH'S CASES (aim +14 mm unless said)")
    k40 = Launcher(40.0, 1500.0, 1.0)
    r40 = Launcher(40.0, 1500.0, 0.35)
    r30 = Launcher(30.0, 2000.0, 0.40)
    r55 = Launcher(55.0, 1500.0, 0.8)
    show("kicker rig 40 V: station A timing, skidding", k40, 14.0, pos_sd=2.1, pos_bias=-1.0, kick_sd=0.17, v_sd=0.07, compensated=False)
    print("%-46s (measured: spread 17 %% by time of flight, 15 of 100 within 5 %%: a slow tail the model lacks)" % "")
    show("Mk2 30 V: station A timing at +8 (6 mm late)", r30, 8.0, pos_sd=1.2, pos_bias=6.0, kick_sd=0.015, v_sd=0.025, compensated=False)
    show("Mk2 30 V: sense-coil trigger at +14, rolling", r30, 14.0, pos_sd=0.5, kick_sd=0.015, v_sd=0.025, compensated=False)
    show("Mk2 40 V: sense-coil trigger, hand-set ball", r40, 14.0, pos_sd=0.5, kick_sd=0.05, v_sd=0.013, compensated=False)
    show("bore-board trigger, 40 V, kick as at 30 V", r40, 14.0, pos_sd=0.3, kick_sd=0.015, v_sd=0.013, compensated=False)
    show("bore-board trigger, 55 V, kick sd 2 %", r55, 14.0, pos_sd=0.3, kick_sd=0.02, v_sd=0.03, compensated=False)

    print("\n2. WHAT THE SPEC ASKS (99.5 %% within +-5 %%), 40 V, entry scatter compensated")
    print("   aiming at the peak (%+.1f mm) and 1.5 mm before it: the largest kick scatter that still passes" % r40.peak_off)
    for aim, lab in ((r40.peak_off, "at the peak"), (r40.peak_off - 1.5, "1.5 mm early")):
        rows = need(r40, aim)
        print("   %-13s %s" % (lab, "   ".join(
            "position sd %.1f mm: %s" % (ps, ("kick sd <= %.1f %%" % (100 * k)) if k is not None else "FAILS at any kick scatter") for ps, k in rows)))
    print("\n   position alone (kick scatter zero): the exit spread it causes at 40 V, aimed at the peak")
    for ps in (0.2, 0.5, 1.0, 2.0, 3.0):
        r = r40.run(r40.peak_off, ps, 0.0)
        print("      position sd %.1f mm -> spread %.2f %%, worst 0.5 %% of launches at %.1f %% of the commanded speed"
              % (ps, 100 * r["sd"], 100 * r["p005"] / r["ref"]))

    print("\n3. ENTRY SPEED, uncompensated: a fixed pulse on a ball that arrives faster or slower")
    for L, lab in ((r30, "30 V, in at 0.40"), (r40, "40 V, in at 0.35"), (r55, "55 V, in at 0.80")):
        d = (np.interp(14.0, OFFS, L.curves[2]) - np.interp(14.0, OFFS, L.curves[0])) / (L.vs[2] - L.vs[0])
        print("   %-18s the kick changes %+.2f m/s per m/s of entry speed: exit changes %.2f per 1 -> %.1f %% of exit per 0.05 m/s"
              % (lab, d, 1 + d, 100 * (1 + d) * 0.05 / (L.v_in + np.interp(14.0, OFFS, L.curves[1]))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
