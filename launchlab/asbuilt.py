#!/usr/bin/env python3
"""launchlab.asbuilt -- the Mk2's coil as it measured, and what that does to a launch.

    python -m launchlab.asbuilt                    # the cases below
    python -m launchlab.asbuilt --volts 32 --target 1.35 --weak 0.024

launchlab.reliability asks what scatter a launcher may have; this is what the one on the bench
HAS (omnimarble-vbench logs/bore_kicks_2026-12-21_23.csv, 800 kicks, HANDOFF.md), put through
the same model, so a layout or a second stage can be judged before it is built.

    the kick            launchlab.hold_table.kick: design.stage_kick at force scale 1.43, the
                        speed the ball has as it leaves the coil (still skidding)
    KICK_SD             kick to kick, the same pulse on the same ball in the same place: 3.4 % of
                        the kick (0.036 m/s on 1.07, by transit time over 282 kicks; the exit
                        pulse's width says 6 %, and station B answers to a fifth of that variance)
    weak kicks          now and then a kick loses part of itself late in the bore. HOW OFTEN is not
                        one number: none in 100, then 6 in 100, same settings, ten minutes apart;
                        7 in 290 at +12 mm / 28 V, 8 in 89 at +14. WEAK_LOSS is the share of the
                        kick each of 26 lost (0.18 is the 0.2 m/s cut-off, not a physical floor)
    SAG                 the windings warm: the kick falls 4.5 % over the first hundred kicks at
                        one every 4 s, then holds
    ENTRY_ERR           what the speed hold does not know: its entry speed is off by about 8 % of
                        the speed (0.024-0.05 m/s at 0.3-0.6 m/s, one board, 8 mm), and that passes
                        to the exit one for one. Two boards a coil's length apart would do ~1 %.
    STALL               the Mk2's lift: at 28 V kicks leaving at 1.03-1.14 m/s did not make the lap,
                        1.18-1.21 sometimes, 1.24 and up did

Nothing here explains a weak kick. It is carried as measured.
"""
import argparse

import numpy as np

from . import hold_table as HT

KICK_SD = 0.034
WEAK_LOSS = (0.18, 0.19, 0.19, 0.19, 0.20, 0.20, 0.20, 0.21, 0.22, 0.25, 0.26, 0.26, 0.27, 0.28, 0.29, 0.30,
             0.32, 0.33, 0.33, 0.34, 0.36, 0.37, 0.41, 0.43, 0.47, 0.75)
WEAK = dict(good=0.0, overall=7 / 290.0, bad=0.06)      # per kick: the good run, all 290, the bad run
SAG, SAG_KICKS = 0.045, 40.0
ENTRY_ERR = 0.08               # of the entry speed, one bore board
ENTRY_ERR_TWO_BOARDS = 0.01    # measured 0.6-1.3 % at 2.1-2.5 m/s, 0.2 % at 0.34: 10 unfired rolls, 2026-12-23
STALL = 1.20                   # m/s at the coil's exit, the Mk2's lift
ON = np.arange(400, 2001, 100)
V_REF = 0.5

_curves = {}


def curve(volts, offset, v_ref=V_REF):
    """(kick at v_ref over ON, d kick / d entry speed over ON) for this bank voltage and fire offset."""
    key = (round(float(volts), 1), float(offset), round(float(v_ref), 2))
    if key not in _curves:
        lo, hi = max(key[2] - 0.25, 0.1), key[2] + 0.25
        g = np.array([HT.kick(key[0], on, key[2], key[1]) for on in ON])
        s = np.array([(HT.kick(key[0], on, hi, key[1]) - HT.kick(key[0], on, lo, key[1])) / (hi - lo) for on in ON])
        _curves[key] = (g, s)
    return _curves[key]


class Stage:
    """One coil. hold=None: a fixed on-time. hold=target: the on-time picked for each ball from its
    measured entry speed to send it out at target (within on_range)."""

    def __init__(self, volts, on_us=2000, offset=12.0, hold=None, on_range=(400, 2000), entry_err=ENTRY_ERR,
                 warm=0.0, v_ref=V_REF):
        self.volts, self.on_us, self.offset, self.hold = volts, on_us, offset, hold
        self.on_range, self.entry_err, self.warm, self.v_ref = on_range, entry_err, warm, v_ref
        self.g, self.s = curve(volts, offset, v_ref)      # the kick about the speed this coil is entered at

    def kick(self, on, v):
        return np.interp(on, ON, self.g) + np.interp(on, ON, self.s) * (v - self.v_ref)

    def fire(self, v, rng, weak_p, kick_sd=KICK_SD):
        n = len(v)
        if self.hold is None:
            on = np.full(n, float(self.on_us))
        else:
            seen = v * (1 + self.entry_err * rng.standard_normal(n))
            lo, hi = self.on_range
            grid = np.arange(lo, hi + 1, 10.0)
            # the on-time whose kick, for the speed SEEN, makes up the difference
            want = self.hold - seen
            k = self.kick(grid[None, :], seen[:, None])
            on = grid[np.argmin(np.abs(k - want[:, None]), axis=1)]
        dv = self.kick(on, v) * (1 - SAG * self.warm) * (1 + kick_sd * rng.standard_normal(n))
        weak = rng.random(n) < weak_p
        dv = dv * np.where(weak, 1 - rng.choice(WEAK_LOSS, n), 1.0)
        return v + dv, on, weak


def launch(stages, v_in=0.35, v_sd=0.07, weak_p=WEAK["overall"], n=200000, seed=1, kick_sd=KICK_SD):
    rng = np.random.default_rng(seed)
    v = np.clip(v_in + v_sd * rng.standard_normal(n), 0.1, None)
    weak_any = np.zeros(n, bool)
    ons = []
    for st in stages:
        v, on, weak = st.fire(v, rng, weak_p, kick_sd)
        weak_any |= weak
        ons.append(on)
    return v, weak_any, ons


def summary(v, ref=None, floor=None):
    ref = float(np.median(v)) if ref is None else ref
    r = v / ref - 1
    out = dict(ref=ref, sd=float(np.std(v[np.abs(r) < 0.15]) / ref), in5=float(np.mean(np.abs(r) <= 0.05)),
               in10=float(np.mean(np.abs(r) <= 0.10)), p005=float(np.percentile(v, 0.5)),
               p0005=float(np.percentile(v, 0.05)))
    out["margin"] = 1 - out["p005"] / ref          # how far below the usual speed 1 launch in 200 falls
    if floor is not None:
        out["below"] = float(np.mean(v < floor))
    return out


def show(name, stages, ref=None, floor=None, **kw):
    v, weak, ons = launch(stages, **kw)
    s = summary(v, ref, floor)
    extra = "" if floor is None else "  below %.2f m/s: 1 in %s" % (floor, ("%.0f" % (1 / s["below"])) if s["below"] > 0 else ">200000")
    print("  %-50s %.2f m/s  within 5 %%: %5.1f %%  10 %%: %5.1f %%  1 in 200 is below %.2f (-%.0f %%)%s"
          % (name, s["ref"], 100 * s["in5"], 100 * s["in10"], s["p005"], 100 * s["margin"], extra))
    return s


VOLTS = (20.0, 24.0, 28.0, 32.0, 38.0, 44.0, 50.0)


def trim_volts(v_in, dv):
    """The lowest bank voltage at which a kick of dv, for a ball entering at v_in, sits in the
    middle half of what 400-2000 us can give: room to correct both ways."""
    for volts in VOLTS:
        g, _ = curve(volts, 12.0, v_in)
        lo, hi = g[0], g[-1]
        if lo + 0.25 * (hi - lo) <= dv <= lo + 0.75 * (hi - lo):
            return volts
    return None


def chain(final, n, v1=1.47, last=0.25):
    """n coils to `final` m/s: the first a fixed full pulse at 28 V (out at v1), the last a held
    trim of `last` m/s, the ones between held in equal steps; every held coil times the ball
    between two boards. -> the stages, or None if a step fits no voltage."""
    if n == 1:
        for volts in VOLTS:
            g, _ = curve(volts, 12.0, 0.35)
            if g[0] + 0.25 * (g[-1] - g[0]) <= final - 0.35 <= g[0] + 0.75 * (g[-1] - g[0]):
                return [Stage(volts, hold=final, v_ref=0.35)]
        return None
    stages = [Stage(28.4, v_ref=0.35)]
    marks = list(np.linspace(v1, final - last, n - 1))[1:] + [final] if n > 2 else [final]
    v = v1
    for m in marks:
        volts = trim_volts(v, m - v)
        if volts is None:
            return None
        stages.append(Stage(volts, hold=m, entry_err=ENTRY_ERR_TWO_BOARDS, v_ref=v))
        v = m
    return stages


def scan():
    print("STAGED LAUNCHERS from this coil as measured: weak kicks 1 in 41 at every coil, the kick's own 3.4 %,")
    print("held coils timing the ball between two boards (1 %; measured 0.6-1.3 % on the Mk2, 2026-12-23)")
    print()
    print("  to m/s  coils  banks V              within 5 %   10 %    1 in 200 slower by   1 in 2000 slower by")
    for final in (1.9, 2.5, 3.2):
        for n in (1, 2, 3, 4):
            for last in ((0.25,) if n < 3 else (0.4, 0.25, 0.15)):
                st = chain(final, n, last=last)
                if st is None:
                    continue
                v, _, _ = launch(st, n=300000)
                s = summary(v, final)
                print("  %.1f     %d      %-20s  %5.1f %%    %5.1f %%      %4.1f %%               %4.1f %%   %s"
                      % (final, n, " ".join("%.0f" % x.volts for x in st), 100 * s["in5"], 100 * s["in10"], 100 * s["margin"],
                         100 * (1 - s["p0005"] / final), "(last coil a %.2f m/s trim)" % last if n > 2 else ""))
        print()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scan", action="store_true", help="staged launchers built from this coil")
    ap.add_argument("--volts", type=float)
    ap.add_argument("--target", type=float, help="hold this exit speed (default: a fixed 2000 us pulse)")
    ap.add_argument("--weak", type=float, default=WEAK["overall"])
    ap.add_argument("--v-in", type=float, default=0.35)
    ap.add_argument("--v-sd", type=float, default=0.07)
    a = ap.parse_args()
    if a.scan:
        scan()
        return 0
    if a.volts:
        st = Stage(a.volts, hold=a.target)
        show("%.0f V, %s, weak kicks %.1f %%" % (a.volts, "hold %.2f" % a.target if a.target else "2000 us", 100 * a.weak),
             [st], ref=a.target, floor=STALL, v_in=a.v_in, v_sd=a.v_sd, weak_p=a.weak)
        return 0

    print("the Mk2's coil as measured; a ball in at 0.35 +- 0.07 m/s; 200000 launches a row\n")
    print("1. ONE COIL, 28 V, a fixed 2000 us pulse (the two runs of 100 on 2026-12-23)")
    for lab, p in (("a good run (no weak kicks)", WEAK["good"]), ("all 290 kicks (1 in 41 weak)", WEAK["overall"]),
                   ("a bad run (6 in 100 weak)", WEAK["bad"])):
        show(lab, [Stage(28.4)], floor=STALL, weak_p=p)
    show("the same, coil warm (the kick 4.5 % down)", [Stage(28.4, warm=1.0)], floor=STALL, weak_p=WEAK["overall"])

    print("\n2. ONE COIL, the speed hold at 1.35 m/s")
    show("28 V (no headroom), 1 in 41 weak", [Stage(28.4, hold=1.35)], ref=1.35, floor=STALL)
    show("32 V, 1 in 41 weak", [Stage(32.4, hold=1.35)], ref=1.35, floor=STALL)
    show("32 V, no weak kicks", [Stage(32.4, hold=1.35)], ref=1.35, floor=STALL, weak_p=0.0)
    show("32 V, entry speed known to 1 %, 1 in 41 weak", [Stage(32.4, hold=1.35, entry_err=ENTRY_ERR_TWO_BOARDS)],
         ref=1.35, floor=STALL)
    show("32 V, entry speed known to 1 %, no weak kicks", [Stage(32.4, hold=1.35, entry_err=ENTRY_ERR_TWO_BOARDS)],
         ref=1.35, floor=STALL, weak_p=0.0)

    print("\n3. WHAT A SECOND COIL BUYS: to 1.9 m/s, weak kicks 1 in 41 at every coil")
    show("one coil, 38 V, hold 1.9", [Stage(38.4, hold=1.9)], ref=1.9)
    show("two coils: 28 V fixed, then 28 V hold 1.9", [Stage(28.4), Stage(28.4, hold=1.9)], ref=1.9)
    show("  ... its entry speed known to 1 %", [Stage(28.4), Stage(28.4, hold=1.9, entry_err=ENTRY_ERR_TWO_BOARDS)], ref=1.9)
    three = [Stage(28.4), Stage(24.0, hold=1.65, entry_err=ENTRY_ERR_TWO_BOARDS),
             Stage(20.0, hold=1.9, entry_err=ENTRY_ERR_TWO_BOARDS)]
    v, _, ons = launch(three)
    print("  (three coils: 28 V fixed, 24 V hold 1.65, 20 V hold 1.9; the last coil's on-times %d-%d us, its kick %.2f m/s)"
          % (np.percentile(ons[2], 1), np.percentile(ons[2], 99), float(np.median(three[2].kick(ons[2], 1.65)))))
    show("three coils, the last a small trim, 1 %", three, ref=1.9)
    show("  ... and no weak kicks anywhere", three, ref=1.9, weak_p=0.0)

    print("\n4. HOW RARE A WEAK KICK HAS TO BE for 99.5 % within +-5 % (one coil, 32 V hold, entry to 1 %)")
    for p in (0.024, 0.01, 0.005, 0.002, 0.0):
        s = summary(launch([Stage(32.4, hold=1.35, entry_err=ENTRY_ERR_TWO_BOARDS)], weak_p=p)[0], 1.35)
        print("  weak 1 in %-6s within 5 %%: %.2f %%" % (("%.0f" % (1 / p)) if p else "never", 100 * s["in5"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
