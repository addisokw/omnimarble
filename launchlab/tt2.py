#!/usr/bin/env python3
"""launchlab.tt2 -- what each Top Thrill 2 launch asks of the bank, at each model scale.

    python -m launchlab.tt2

The ride (omnimarble-vbench docs/TOP_THRILL_2_SCALE.md): launch 1 forwards from the merge, part
way up the top hat and back; launch 2 backwards up the spike and back; launch 3 forwards over the
top hat, a fixed gap after launch 2. Speeds at the model's present 1:350 are the game's; other
scales follow as sqrt(length) (Froude), times as sqrt too.

For each launch: the kick it needs (exit - entry), the bank voltage whose PEAK kick is that
(1500 us, the calibrated model: lag 300 us), the energy that kick takes from the bank, and -- for
launch 3 -- whether the bank is back in the gap after launch 2 (5 cans through 22 ohm from a
supply at the launch-3 voltage: the firmware fires at 96 % of it).
"""
import math

import numpy as np

from . import design as D
from .reliability import EDGE_MM, FORCE_SCALE, LAG_US

SCALE0 = 350.0
# (name, entry m/s, exit m/s) at 1:350; launch 3 by layout
LAUNCHES = (("1  forwards", 0.20, 1.55), ("2  backwards", 1.20, 2.15),
            ("3  under the hat", 1.00, 3.30), ("3  over the top", 1.00, 3.90))
GAP_23_S = 0.8
R_CHARGE, CANS = 22.0, 5
OFFS = np.arange(8.0, 20.1, 1.0)


def peak_kick(volts, v_in, on_us=1500.0):
    st = D.Stage(bank_v=volts, on_us=on_us)
    return max(D.stage_kick(st, v_in, offsets=[o - EDGE_MM], force_scale=FORCE_SCALE, lag_us=LAG_US)["dv"] for o in OFFS)


def volts_for(kick, v_in):
    """Bank voltage whose peak kick at v_in is `kick` (bisection; None above 60 V)."""
    if peak_kick(60.0, v_in) < kick:
        return None
    lo, hi = 10.0, 60.0
    for _ in range(14):
        mid = (lo + hi) / 2
        if peak_kick(mid, v_in) < kick:
            lo = mid
        else:
            hi = mid
    return hi


def pulse(volts, on_us=1500.0):
    """(energy taken from the bank J, bank voltage left) for a pulse from `volts`."""
    st = D.Stage(bank_v=volts, on_us=on_us)
    C = D.electrical(st)[3]
    e = D.stage_kick(st, 1.0, offsets=[14.0 - EDGE_MM], force_scale=FORCE_SCALE, lag_us=LAG_US)["e_bank"]
    return e, math.sqrt(max(volts * volts - 2 * e / C, 0.0))


def recharge_s(v_from, v_supply, frac=0.96):
    tau = R_CHARGE * CANS * D.CAN_F
    return tau * math.log((v_supply - v_from) / (v_supply * (1 - frac)))


def main():
    print("model: lag %.0f us, force x %.2f; 1500 us pulses; bank limit 55 V\n" % (LAG_US, FORCE_SCALE))
    for scale in (350.0, 530.0, 700.0):
        k = math.sqrt(SCALE0 / scale)
        print("1:%d  (speeds x %.2f, launch 2 -> 3 gap %.2f s)" % (scale, k, GAP_23_S * k))
        v2 = None
        for name, vi, vo in LAUNCHES:
            vi, vo = vi * k, vo * k
            need = vo - vi
            v = volts_for(need, vi)
            e = pulse(v)[0] if v else None
            note = ""
            if name.startswith("2"):
                v2 = v
            if name.startswith("3") and v and v2:
                # the supply sits at launch 3's voltage; launch 2 fired from v2 (a shorter pulse if v2 < v)
                left = pulse(min(v2, v))[1]
                t = recharge_s(left, v)
                note = "  recharge after launch 2: %.2f s for a %.2f s gap -> %s" % (t, GAP_23_S * k, "OK" if t <= GAP_23_S * k else "TOO SLOW")
            print("   launch %-18s in %.2f -> out %.2f m/s: kick %.2f  ->  %s%s%s" % (
                name, vi, vo, need, ("%.0f V" % v) if v else "more than 60 V",
                (" (%s)" % ("inside 55 V" if v <= 55 else "OVER the 55 V limit")) if v else "",
                (", %.1f J from the bank" % e) if e else "") + note)
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
