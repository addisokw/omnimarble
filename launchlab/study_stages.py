#!/usr/bin/env python3
"""launchlab.study_stages -- one big coil against several small ones, before the model is closed.

    python -m launchlab.study_stages

Every design uses the PCB6L board that exists (20 in hand), the same cans, and stays at or under
55 V. Each stage has its own cans and fires at its own best position; on-time per stage is the
best of 500/1000/1500/2000 us. Because the force model is open, every design is run under three
readings of the bench data (docs/LAUNCHLAB.md):

  A  physics as written, the ball's magnetisation lagging 350 us   (the central reading)
  B  no lag, force x 0.72                                           (a constant, as fitted at 1000 us)
  C  lag 500 us, force x 1.16                                       (the other end of the trade-off)

A design choice that holds under all three does not have to wait for the measurements.
"""
import itertools

from . import design as D

READINGS = (("A", dict(force_scale=1.0, lag_us=350.0)),
            ("B", dict(force_scale=0.72, lag_us=0.0)),
            ("C", dict(force_scale=1.16, lag_us=500.0)))
ONS = (500.0, 1000.0, 1500.0, 2000.0)
V_IN = 0.5


def best_chain(n_stages, boards, cans, bank_v, reading, v_in=V_IN):
    """Greedy per stage: the on-time that gives this stage's best kick at the speed it sees."""
    v, tot = v_in, dict(e=0.0, heat=0.0, ipk=0.0, ons=[])
    for _ in range(n_stages):
        best = None
        for on in ONS:
            st = D.Stage(boards=boards, parallel=boards, cans=cans, bank_v=bank_v, on_us=on)
            k = D.stage_kick(st, v, **reading)
            # the gain per joule matters as much as the gain: prefer the shorter pulse within 3%
            if best is None or k["dv"] > best[1]["dv"] * 1.03:
                best = (on, k)
        on, k = best
        v += k["dv"]
        tot["e"] += k["e_bank"]; tot["heat"] += k["heat"]; tot["ipk"] = max(tot["ipk"], k["i_pk"]); tot["ons"].append(int(on))
    return v, tot


def main():
    designs = [
        ("1 x 14 boards, 5 cans (as built)", 1, 14, 5),
        ("2 x 7 boards, 3 cans each", 2, 7, 3),
        ("3 x 5 boards, 2 cans each", 3, 5, 2),
        ("4 x 5 boards, 2 cans each", 4, 5, 2),
        ("5 x 4 boards, 1 can each", 5, 4, 1),
        ("6 x 3 boards, 1 can each", 6, 3, 1),
    ]
    for V in (30.0, 40.0, 55.0):
        print("\nbank %.0f V, ball in at %.1f m/s -- exit speed m/s under readings A / B / C; energy and heat for A" % (V, V_IN))
        print("%-34s %6s %5s | %5s %5s %5s | %7s %7s %6s %6s  %s" % (
            "design", "boards", "cans", "A", "B", "C", "bank J", "heat J", "eff %", "I_pk A", "on-times us (A)"))
        for name, n, b, c in designs:
            res = {}
            for tag, rd in READINGS:
                res[tag] = best_chain(n, b, c, V, rd)
            vA, tA = res["A"]
            ke = 0.7 * D.BALL_M * (vA ** 2 - V_IN ** 2)
            print("%-34s %6d %5d | %5.2f %5.2f %5.2f | %7.1f %7.1f %6.2f %6.0f  %s" % (
                name, n * b, n * c, vA, res["B"][0], res["C"][0], tA["e"], tA["heat"],
                100 * ke / tA["e"], tA["ipk"], tA["ons"]))


if __name__ == "__main__":
    main()
