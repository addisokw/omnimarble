#!/usr/bin/env python3
"""launchlab.study_v2 -- first numbers for a v2 driver: low voltage, a lot of capacitance, 4 channels.

    python -m launchlab.study_v2

Three questions, all with the model as calibrated on the bench with the liner in (force x 1.43,
magnetisation lag 300 us, kick x 0.89; hold_table.py), a ball arriving at 0.8 m/s, each stage
fired at its own best position and its best on-time:

  1  the coil that exists (14 boards in parallel), at lower bank voltages, with more cans
  2  the same board outline wound with fewer turns per layer: what a low-voltage coil looks like
  3  four channels: four short stacks in a row, against one stack of the same boards

What comes out of each: the kick, the on-time, the peak current the switch sees, the energy the
bank gives up and the heat left in the coil.
"""
from dataclasses import replace

from . import design as D

FS, LAG, KS = 1.43, 300.0, 0.89
ONS = (500.0, 750.0, 1000.0, 1500.0, 2000.0, 3000.0, 4000.0, 6000.0)
V_IN = 0.8


def best(st, v_in=V_IN, ons=ONS):
    """The on-time with the most kick, but no longer than it needs: the shortest within 2 %."""
    rows = [(on, D.stage_kick(replace(st, on_us=on), v_in, FS, LAG)) for on in ons]
    top = max(k["dv"] for _, k in rows)
    for on, k in rows:
        if k["dv"] >= 0.98 * top:
            return on, k


def line(tag, st, v_in=V_IN):
    on, k = best(st, v_in)
    c = st.cans * D.CAN_F
    print("  %-26s %5.1f mF  %5.2f m/s  %4d us  %5d A  %5.1f J of %5.1f  heat %4.1f J  L %5.1f uH  R %5.1f mohm"
          % (tag, c * 1e3, k["dv"] * KS, on, k["i_pk"], k["e_bank"], 0.5 * c * st.bank_v ** 2, k["heat"],
             k["L_uH"], k["R_mohm"]))
    return k["dv"] * KS


def main():
    print("1  the coil that exists (14 boards in parallel)")
    for v in (12, 16, 20, 24, 30, 36, 48):
        for cans in (7, 14, 28, 56):
            line("%2d V, %2d cans" % (v, cans), D.Stage(bank_v=v, cans=cans))
        print()
    print("2  fewer turns per layer, 14 boards in parallel, 28 cans")
    for turns in (8, 6, 4, 3, 2):
        for v in (12, 20, 24):
            line("%d turns/layer, %2d V" % (turns, v),
                 D.Stage(bank_v=v, cans=28, turns_per_layer=turns))
        print()
    print("3  four channels against one, 24 V, 28 cans in all (7 a stage, or all 28 on the one)")
    for turns in (8, 4, 2):
        for boards in (3, 5):
            v, tot_e, ipk = V_IN, 0.0, 0.0
            for i in range(4):
                st = D.Stage(bank_v=24, cans=7, boards=boards, parallel=boards, turns_per_layer=turns)
                on, k = best(st, v)
                v += k["dv"] * KS
                tot_e += k["e_bank"]
                ipk = max(ipk, k["i_pk"])
            print("  4 x %d boards, %d turns/layer:   0.8 -> %.2f m/s   %5.1f J from the banks   peak %d A"
                  % (boards, turns, v, tot_e, ipk))
        st = D.Stage(bank_v=24, cans=28, boards=14, parallel=14, turns_per_layer=turns)
        on, k = best(st)
        print("  1 x 14 boards, %d turns/layer:  0.8 -> %.2f m/s   %5.1f J from the bank    peak %d A"
              % (turns, V_IN + k["dv"] * KS, k["e_bank"], k["i_pk"]))
        print()


if __name__ == "__main__":
    main()
