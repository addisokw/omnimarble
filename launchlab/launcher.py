"""launcher.py -- what a launcher AS CONFIGURED can do: one coil, its bank, its supply.

    python -m launchlab.launcher --cans 6 --supply 52
    python -m launchlab.launcher --cans 8 --supply 48 --r-charge 10
    python -m launchlab.launcher --cans 6 --supply 52 --seq "0:0.2:1.55, 2.0:1.2:2.15, 2.8:1.0:3.9"

The question this answers is "given this hardware, what can be built?", not "what does ride X
need?". A ride is one input (--seq); the capability tables are the output either way:

  1. the kick against pulse length, from a full bank;
  2. the bank after a pulse, and how it comes back (supply, charge resistor, current limit);
  3. REPEATED kicks: the kick a launcher can give every T seconds, for ever -- the recharge
     limit in the form a designer can use;
  4. any sequence of launches (time, speed in, speed out): the bank at each, the pulse it
     takes, and how much is in hand.

What is measured and what is not (2026-12-28, vbench HANDOFF.md 7d):
  - kick: design.stage_kick at force scale 1.43, lag 300 us, times KICK_SCALE = 0.90 (measured /
    model over full-pulse shots with five, six and seven cans, 29-54 V). Pulses longer than
    2000 us: at 39 V with seven cans the rig gained 12-13 % in rolling speed at 3000 and 4000 us
    (by station B; the model says 8-9 %), level from 3000. Not tried at other voltages, and
    this table stops at 2000 us. Above ~52 V the rig's kick
    stops growing and the model's does not: figures above 52 V are marked.
  - bank after a pulse: the model leaves it 2-3 V LOWER than measured after full pulses, so the
    drain here is on the heavy side.
  - recharge: the supply through R_charge into cans x CAN_F_SLOW, the supply held to i_limit.
    MEASURED with six cans, 22 ohm and the supply set to 1 A, then 1.5 A (vbench `bankseq` +
    host/recharge.py, 2026-12-28): the supply limits at 1.0 A until the bank passes ~28 V, then
    tau 0.25-0.28 s; at 1.5 A no limit is seen and the bank is 0.3 V higher at a full pulse 0.8 s
    after a full one (47.58 against 47.29), as predicted in direction (0.5 V predicted). Give --i-limit: without it the first 0.2 s of a refill is too quick. A
    single curve fitted across both phases reads tau 0.30 s and is wrong. Other can counts and
    resistors are this scaled. Checked once away from the fit: seven cans, 38.9 V, 1 A: the bank
    at a 3000 us pulse 0.8 s after a 500 us one 38.41 V (model 38.36), after a 3000 us one
    36.20 V (36.13); the cans fit 2.1 mF each there and a full refill is 2-8 % slower than this.
  - entry speeds above ~1.3 m/s: no kick has been measured there.

Speeds: `kick` is at the coil's exit board, the ball still sliding. A rolling ball keeps 5/7 of
it: rolling gain = kick x 5/7. --seq is in ROLLING speeds, in and out.
"""
import argparse
import math
from dataclasses import dataclass, field

import numpy as np

from . import design as D
from . import hold_table as HT

KICK_SCALE = 0.90            # measured / model. Seven cans, 29-48 V, four shots: 0.89-0.90. Six cans: 0.91-0.94 (and
                             # 0.99-1.02 on one pair at 52 V). Five: 0.86-0.98. It was 0.93 until 2026-12-28.
CAN_F_SLOW = 2.0e-3          # F a can at the recharge's pace: 11.4-12.9 mF for six over eight records, mean 12.0
                             # (vbench `bankseq`, 2026-12-28: four with the supply at 1 A, four at 1.5 A, the
                             # same capacitance from both). An LCR meter at 1 kHz reads 1.86-1.9 mF a can.
V_TRUSTED = 52.0             # above this the rig's kick flattens and the model's does not
ON_GRID = np.arange(300.0, 2001.0, 100.0)
V_GRID = np.arange(16.0, 56.1, 4.0)
V_REF_IN = (0.3, 1.3)


@dataclass
class Launcher:
    cans: int = 5
    supply_v: float = 48.0
    r_charge: float = 22.0           # ohm, between the supply and the bank
    i_limit: float = None            # the supply's current limit, A (None: none)
    tau: float = None                # measured recharge time constant, s (overrides r_charge x C)
    offset: float = 12.0             # fire point, mm past the entry face
    on_range: tuple = (400.0, 2000.0)
    _k: np.ndarray = field(default=None, repr=False)
    _s: np.ndarray = field(default=None, repr=False)

    # --- the pulse ------------------------------------------------------------------------
    def _tables(self):
        if self._k is None:
            k0 = np.zeros((len(V_GRID), len(ON_GRID)))
            k1 = np.zeros_like(k0)
            for i, v in enumerate(V_GRID):
                for j, on in enumerate(ON_GRID):
                    st = D.Stage(bank_v=float(v), on_us=float(on), cans=self.cans)
                    # stage_kick integrates one ball; two entry speeds give the kick's slope with it
                    a = D.stage_kick(st, V_REF_IN[0], offsets=[self.offset - HT.RL.EDGE_MM],
                                     force_scale=HT.FORCE_SCALE, lag_us=HT.RL.LAG_US)["dv"]
                    b = D.stage_kick(st, V_REF_IN[1], offsets=[self.offset - HT.RL.EDGE_MM],
                                     force_scale=HT.FORCE_SCALE, lag_us=HT.RL.LAG_US)["dv"]
                    k0[i, j] = a
                    k1[i, j] = (b - a) / (V_REF_IN[1] - V_REF_IN[0])
            self._k, self._s = k0 * KICK_SCALE, k1 * KICK_SCALE
        return self._k, self._s

    def kick(self, v_bank, on_us, v_in=0.3):
        """Speed gained at the exit board, m/s."""
        k, s = self._tables()
        v = min(max(v_bank, V_GRID[0]), V_GRID[-1])
        row = np.array([np.interp(v, V_GRID, k[:, j]) for j in range(len(ON_GRID))])
        slope = np.array([np.interp(v, V_GRID, s[:, j]) for j in range(len(ON_GRID))])
        g = row + slope * (v_in - V_REF_IN[0])
        scale = (v_bank / V_GRID[0]) ** 2 if v_bank < V_GRID[0] else 1.0
        return float(np.interp(on_us, ON_GRID, g)) * scale

    def on_for(self, kick, v_bank, v_in=0.3):
        """The shortest pulse in on_range that gives `kick` from this bank, or None."""
        ons = np.arange(self.on_range[0], self.on_range[1] + 1, 10.0)
        g = np.array([self.kick(v_bank, on, v_in) for on in ons])
        g = np.maximum.accumulate(g)
        if g[-1] < kick:
            return None
        return float(ons[int(np.searchsorted(g, kick))])

    def bank_after(self, v_bank, on_us):
        """The bank at the end of the gate (series RLC, as design.current)."""
        st = D.Stage(bank_v=float(v_bank), on_us=float(on_us), cans=self.cans)
        L, R, _, _, _ = D.electrical(st)
        C = self.cans * D.CAN_F
        rl = R + D.R_FIXED + D.CAN_ESR / self.cans
        i, vc, dt = 0.0, float(v_bank), 4e-6
        for _ in range(int(on_us * 1e-6 / dt)):
            di = (vc - rl * i) / L
            vc -= i * dt / C
            i = max(i + di * dt, 0.0)
        return max(vc, 0.0)

    # --- the recharge ---------------------------------------------------------------------
    def tau_s(self):
        return self.tau if self.tau else self.r_charge * self.cans * CAN_F_SLOW

    def recharge(self, v0, t_s):
        """The bank t_s after it was left at v0."""
        tau, vs = self.tau_s(), self.supply_v
        if not self.i_limit:
            return vs - (vs - v0) * math.exp(-t_s / tau)
        r_eff = tau / (self.cans * CAN_F_SLOW)               # the resistance tau stands for
        c = tau / r_eff
        v, dt = v0, 1e-3
        for _ in range(int(t_s / dt)):
            v += min((vs - v) / r_eff, self.i_limit) * dt / c
        return v

    # --- what a designer asks -------------------------------------------------------------
    def repeated(self, period_s, on_us, v_in=0.3, n=60):
        """The same pulse every period_s, for ever: (bank at each fire, kick), once settled."""
        v = self.supply_v
        for _ in range(n):
            v = self.recharge(self.bank_after(v, on_us), period_s)
        return v, self.kick(v, on_us, v_in)

    def sequence(self, launches):
        """launches: [(t_s, v_in rolling, v_out rolling)] -> a row each, the bank carried through.
        The pulse is the shortest that gives the kick; if none does, the full pulse is fired."""
        rows, v, t_prev = [], self.supply_v, None
        for t, vi, vo in launches:
            if t_prev is not None:
                v = self.recharge(v, t - t_prev)
            need = (vo - vi) * 7.0 / 5.0
            full = self.kick(v, self.on_range[1], vi)
            on = self.on_for(need, v, vi)
            fired = on if on is not None else self.on_range[1]
            got = need if on is not None else full
            rows.append(dict(t=t, v_in=vi, v_out=vo, need=need, bank=v, on=on, full=full,
                             in_hand=full / need - 1.0, out=vi + got * 5.0 / 7.0))
            v, t_prev = self.bank_after(v, fired), t
        return rows


def report(L, seq=None):
    mark = lambda v: " *" if v > V_TRUSTED else ""
    print("LAUNCHER: %d cans, supply %.1f V, %.0f ohm%s; recharge tau %.2f s%s; fire +%.0f mm; kicks x %.2f (measured / model)"
          % (L.cans, L.supply_v, L.r_charge, (", limit %.1f A" % L.i_limit) if L.i_limit else "", L.tau_s(),
             " (given)" if L.tau else " (R x C, C from the six-can measurement)" + ("" if L.i_limit else "; NO supply limit given"), L.offset, KICK_SCALE))
    print()
    print("1. One pulse from a full bank (ball in at 0.3 m/s)%s" % mark(L.supply_v))
    print("     on us   kick at exit   rolling gain   bank after   back to 96 % in")
    for on in (400, 600, 800, 1000, 1200, 1500, 2000):
        k = L.kick(L.supply_v, on)
        va = L.bank_after(L.supply_v, on)
        t96 = L.tau_s() * math.log(max((L.supply_v - va) / (0.04 * L.supply_v), 1.0))
        print("     %5d     %5.2f          %5.2f         %5.1f V       %.2f s" % (on, k, k * 5 / 7, va, t96))
    print()
    print("2. The same pulse again and again: the rolling gain it settles at, against the time between kicks")
    periods = (0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 4.0)
    print("     on us  " + "".join("%8.1f s" % p for p in periods))
    for on in (500, 1000, 2000):
        print("     %5d  " % on + "".join("%8.2f  " % (L.repeated(p, on)[1] * 5 / 7) for p in periods))
    print("     bank at each fire, full pulse: " + "  ".join("%.1f V" % L.repeated(p, 2000)[0] for p in periods))
    print()
    print("3. The largest rolling gain, by how fast the ball arrives (full pulse, full bank)%s" % mark(L.supply_v))
    print("     " + "   ".join("in %.1f: %.2f" % (vi, L.kick(L.supply_v, 2000, vi * 1.0) * 5 / 7) for vi in (0.2, 0.5, 1.0, 1.5, 2.0))
          + "     (entries above ~1.3 m/s are unmeasured)")
    if seq:
        print()
        print("4. The sequence asked for (rolling speeds)")
        print("     t s    in -> out    kick needed   bank    pulse     full pulse would give   in hand")
        for r in L.sequence(seq):
            print("     %4.2f   %.2f -> %.2f   %5.2f        %5.1f V  %s   %5.2f                   %+5.0f %%%s"
                  % (r["t"], r["v_in"], r["v_out"], r["need"], r["bank"],
                     ("%4d us" % r["on"]) if r["on"] else "CANNOT", r["full"], 100 * r["in_hand"],
                     "" if r["on"] else "   -> leaves at %.2f" % r["out"]))
    if L.supply_v > V_TRUSTED:
        print()
        print("* above %.0f V the rig's kick stops growing and the model's does not: these are optimistic." % V_TRUSTED)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cans", type=int, default=5)
    ap.add_argument("--supply", type=float, default=48.0)
    ap.add_argument("--r-charge", type=float, default=22.0)
    ap.add_argument("--i-limit", type=float)
    ap.add_argument("--tau", type=float, help="measured recharge time constant, s (vbench host/recharge.py)")
    ap.add_argument("--offset", type=float, default=12.0)
    ap.add_argument("--seq", help='launches as "t:in:out, ..." in seconds and rolling m/s')
    a = ap.parse_args()
    seq = None
    if a.seq:
        seq = [tuple(float(x) for x in p.strip().split(":")) for p in a.seq.split(",")]
    report(Launcher(cans=a.cans, supply_v=a.supply, r_charge=a.r_charge, i_limit=a.i_limit, tau=a.tau, offset=a.offset), seq)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
