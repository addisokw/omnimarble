"""launchlab.design -- evaluate a launcher DESIGN: one or more coil stages, each with its bank.

For comparing architectures before the force model is closed. Geometry, inductance, resistance
and the force on the ball come from omnimarble-vbench's pcbcoil (Stack, Coil, ForceMap: the
model whose as-built numbers are pinned in tests); the circuit and the ball are here so that a
stage can have its own bank, the ball's magnetisation can lag the field, and stages can be
chained.

    st = Stage(boards=14, parallel=14, cans=5, bank_v=30, on_us=1500)
    r = run([st], v_in=0.5, lag_us=350)        # -> speeds, energy, heat, peak current

Open physics are arguments, never constants: force_scale (1 = the physics as written),
lag_us (first-order lag of the ball's magnetisation; docs/LAUNCHLAB.md finding 5), keep (the
share of the kick the ball keeps once it is rolling again).

A stage is `boards` identical boards (the PCB6L layout by default) with their turns in series
within a board and the boards wired `parallel` at a time (parallel == boards: all in parallel,
as built; parallel == 1: all in series). Wiring only matches the coil to the bank: the same
ampere-turns flow either way.
"""
import math
import os
import sys
from dataclasses import dataclass

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
VBENCH = os.path.join(os.path.dirname(REPO), "omnimarble-vbench")
sys.path.insert(0, os.path.join(VBENCH, "pcbcoil"))
import pcbcoil as P  # noqa: E402

MU0 = 4e-7 * math.pi
CAN_F = 1674e-6               # per can in the pulse, F: the 5-can series-RLC fit is 8370 uF
                              # (1909 uF each at 100 Hz, firmware/config.py)
CAN_ESR = 0.048 * 1.3         # per can at the pulse's frequency (pcbcoil.R_EXT's rule)
R_FIXED = 0.0165              # FETs, shunt, bus, leads (ohm): with the ESR above it makes the
                              # 5-can loop's measured 141.3 mohm around the coil's 112.3
R_MEASURED = 1.295            # the coil's resistance in the pulse over ideal DC copper's: the
                              # series-RLC fit to the blanks gives the stack 112.3 mohm against
                              # 86.7 (the LCR meter at 1 kHz: 110.1; plating, vias, the spiral's
                              # real length, and the current crowding of a pulse)
BALL_M = 0.0085               # measured (track/rig.py); pcbcoil.BALL_M is 7850 x volume = 8.4 g


@dataclass(frozen=True)
class Stage:
    boards: int = 14
    parallel: int = 14            # boards per parallel group; boards/parallel groups in series
    cans: int = 5
    bank_v: float = 30.0
    on_us: float = 1500.0
    board_t: float = 1.068e-3     # as built (pcbcoil/BRINGUP.md 2c)
    pitch: float = 1.2375e-3      # 14 boards in 17.15 mm
    layers: int = 6
    oz: float = 2.0
    # the as-built spiral (pcbcoil/review_sim.py): 8 rings of 0.62 mm in a copper band of
    # r 8.45-15.05 mm stand for its 7.2 series turns per layer (turn_scale 0.9)
    turns_per_layer: int = 8
    turn_scale: float = 0.9
    r_in: float = 8.45e-3
    r_out: float = 15.05e-3
    gap: float = 0.2e-3

    def coil(self):
        s = P.Stack(n_boards=self.boards, board_t=self.board_t, cu=(self.oz,) * self.layers,
                    turns_per_layer=self.turns_per_layer, r_in=self.r_in, r_out=self.r_out,
                    gap=self.gap, gap_board=self.pitch - self.board_t)
        return s.coil()


_cache = {}


def electrical(st):
    """(L, R_coil, force map, coil centre z, ampere-turn factor: turn current per terminal amp)."""
    key = (st.boards, st.parallel, st.board_t, st.pitch, st.layers, st.oz, st.turns_per_layer,
           st.turn_scale, st.r_in, st.r_out, st.gap)
    if key not in _cache:
        c = st.coil()
        L1, R1 = c.inductance(), c.resistance()        # every turn of every board in series
        groups = st.boards / st.parallel               # series groups
        p = st.parallel
        # p boards in parallel carry I/p each; tightly coupled, so L and R both go as 1/p^2
        ts = st.turn_scale
        L, R = L1 * ts ** 2 / p ** 2, R1 * ts * R_MEASURED / p ** 2
        zc, _ = c.z_center()
        fm = P.ForceMap(c, np.linspace(zc - 0.07, zc + 0.07, 561))
        _cache[key] = (L, R, fm, zc, ts / p)
    return _cache[key]


def current(st, L, R, dt, t_end=8e-3):
    """Gate on for on_us from the stage's own bank, then the freewheel through the coil."""
    C = st.cans * CAN_F
    R_loop = R + R_FIXED + CAN_ESR / st.cans
    n = int(t_end / dt)
    I = np.zeros(n)
    i, Vc = 0.0, st.bank_v
    t_on = st.on_us * 1e-6
    heat = 0.0
    for k in range(n):
        if k * dt < t_on and Vc > 0:
            di = (Vc - R_loop * i) / L
            Vc -= i * dt / C
            heat += i * i * R * dt
        else:
            di = (-(R + P.R_FW) * i - (P.V_FW if i > 0 else 0.0)) / L
            heat += i * i * R * dt
        i = max(i + di * dt, 0.0)
        I[k] = i
    return I, 0.5 * C * (st.bank_v ** 2 - max(Vc, 0.0) ** 2), heat


def stage_kick(st, v_in, force_scale=1.0, lag_us=0.0, dt=4e-6, offsets=None):
    """The best kick this stage gives a ball arriving at v_in, over the fire position.
    -> dict(dv translational, offset mm past the entry face, I_pk, e_bank J, heat J)."""
    L, R, fm, zc, at = electrical(st)
    I, e_bank, heat = current(st, L, R, dt)
    half = 0.5 * st.boards * st.pitch
    offs = np.arange(-14.0, 30.1, 1.0) if offsets is None else np.asarray(offsets, float)
    z = zc - half + offs * 1e-3
    v = np.full(len(z), float(v_in))
    ie = 0.0
    a = min(dt / (lag_us * 1e-6), 1.0) if lag_us > 0 else 1.0
    idx = np.arange(len(fm.zc))
    for i in I:
        it = i * at                                   # current in each turn
        ie += (it - ie) * a                           # what the ball's magnetisation has caught up to
        if i > 0.5 or ie > 1e-3:
            x = np.interp(z, fm.zc, idx)
            i0 = np.clip(np.floor(x).astype(int), 0, len(fm.zc) - 2)
            f = (x - i0)[:, None]
            b = (1 - f) * fm.b[i0] + f * fm.b[i0 + 1]
            g = (1 - f) * fm.g[i0] + f * fm.g[i0 + 1]
            M = np.minimum(P.CHI * ie * b, P.BSAT) / MU0
            v = v + force_scale * np.sum(fm.wv * M * it * g, axis=1) / BALL_M * dt
        z = z + v * dt
    j = int(np.argmax(v))
    return dict(dv=float(v[j] - v_in), offset_mm=float(offs[j]), i_pk=float(I.max()),
                e_bank=float(e_bank), heat=float(heat), L_uH=L * 1e6, R_mohm=R * 1e3)


def run(stages, v_in, force_scale=1.0, lag_us=0.0, keep=1.0):
    """A ball through the stages in order, each fired at its own best position.
    `keep` applies once, at the end (the ball is sliding between closely spaced stages)."""
    v = float(v_in)
    out = dict(stages=[], e_bank=0.0, heat=0.0, i_pk=0.0)
    for st in stages:
        k = stage_kick(st, v, force_scale, lag_us)
        v += k["dv"]
        out["stages"].append(k)
        out["e_bank"] += k["e_bank"]; out["heat"] += k["heat"]; out["i_pk"] = max(out["i_pk"], k["i_pk"])
    out["v_out"] = float(v_in + keep * (v - v_in))
    ke = 0.7 * BALL_M * (out["v_out"] ** 2 - v_in ** 2)      # rolling ball: 0.7 m v^2
    out["ball_j"] = ke
    out["efficiency"] = ke / out["e_bank"] if out["e_bank"] > 0 else 0.0
    return out
