#!/usr/bin/env python3
"""launchlab.exit_speed -- a kick's exit speed from how long the ball took to reach the exit board.

    python -m launchlab.exit_speed LOG [LOG ...]          # per kick, and the two estimates compared
    python -m launchlab.exit_speed --fit LOG [LOG ...]    # also re-fit EXIT_MM to these logs

LOG is omnimarble-vbench console output holding the bore trigger's BORE| and BOREX| lines.

The exit bore board gives a speed from its pulse's width at half height. Kick to kick that width
is off by about 4.5 % in a way that is not the launcher (2026-12-23: the pulse changes shape, and
station B answers to only a fifth of its variance). The TIME the ball takes from the gate to the
exit board does not depend on the pulse's width at all, only on when its middle comes.

So, per kick: the model (launchlab.design, as hold_table) is run from the gate -- the ball at the
fire offset, moving at its measured entry speed, the bank at its measured voltage, the on-time
that was applied -- for a range of force scales, following the ball to the exit board's plane.
Each scale gives a transit time and a speed there. The measured transit time picks the scale;
the speed that goes with it is the estimate. Nothing is scaled by a guessed percentage: a kick
that really was weaker took longer, by an amount the model works out for that kick's own
voltage, on-time and entry speed.

What it leans on, and how hard:
  the fire position     the trigger's aim (within 0.25 mm: host/borecheck.py gate); 1 mm is 3.7 %
  the entry speed       only through the first two milliseconds: 0.05 m/s is 0.1 mm of 27
  EXIT_MM               where the ball is when the exit pulse's middle comes; ONE number for
                        every voltage and on-time, fitted so the two estimates agree on average
  DECEL                 what the bore takes from a coasting ball (config.BORE_CARRY_DECEL)
  the force's SHAPE     in time; its size is what is being solved for
"""
import argparse
import re
import sys

import numpy as np

from . import design as D
from . import reliability as RL

FACE_MM = 22.78
ENTRY_MM, EXIT_MM = -16.34, 16.34      # the bore boards' planes, mm from the coil's centre
EXIT_SHIFT_MM = -0.46                  # the pulse's middle against the board's plane: --fit on 260
                                       # kicks, 28-48 V, 400-2000 us, +12 and +14 mm, 2026-12-23
DECEL = 1.0                            # m/s2
SCALES = np.arange(0.5, 2.61, 0.05)


def flight(volts, on_us, v_in, offset_mm, exit_mm, scales=SCALES, dt=4e-6, cans=5):
    """(seconds from the gate to the exit plane, speed there) for each force scale."""
    st = D.Stage(bank_v=float(volts), on_us=float(on_us), cans=int(cans))
    L, R, fm, zc, at = D.electrical(st)
    I, _, _ = D.current(st, L, R, dt)
    n = len(scales)
    z = np.full(n, zc + (offset_mm - FACE_MM) * 1e-3)
    z_end = zc + exit_mm * 1e-3
    v = np.full(n, float(v_in))
    T = np.full(n, np.nan)
    ie = 0.0
    a = min(dt / (RL.LAG_US * 1e-6), 1.0)
    idx = np.arange(len(fm.zc))
    for k, i in enumerate(I):
        it = i * at
        ie += (it - ie) * a
        if i > 0.5 or ie > 1e-3:
            x = np.interp(z, fm.zc, idx)
            i0 = np.clip(np.floor(x).astype(int), 0, len(fm.zc) - 2)
            f = (x - i0)[:, None]
            b = (1 - f) * fm.b[i0] + f * fm.b[i0 + 1]
            g = (1 - f) * fm.g[i0] + f * fm.g[i0 + 1]
            M = np.minimum(D.P.CHI * ie * b, D.P.BSAT) / D.MU0
            v = v + scales * np.sum(fm.wv * M * it * g, axis=1) / D.BALL_M * dt
        v = np.maximum(v - DECEL * dt, 0.01)
        z_new = z + v * dt
        hit = np.isnan(T) & (z_new >= z_end)
        if hit.any():
            T[hit] = (k + (z_end - z[hit]) / (z_new[hit] - z[hit])) * dt
        z = z_new
    v_end = v.copy()
    rest = np.isnan(T)
    if rest.any():                       # coasting, slowing at DECEL, from the end of the pulse
        d = z_end - z[rest]
        disc = np.maximum(v[rest] ** 2 - 2 * DECEL * d, 1e-6)
        T[rest] = len(I) * dt + (v[rest] - np.sqrt(disc)) / DECEL
        v_end[rest] = np.sqrt(disc)
    return T, v_end


_cache = {}


def from_transit(volts, on_us, v_in, offset_mm, t_s, exit_mm=None):
    """(exit speed m/s, the force scale that gives this transit time)."""
    exit_mm = EXIT_MM + EXIT_SHIFT_MM if exit_mm is None else exit_mm
    key = (round(volts * 4) / 4, int(on_us), round(v_in / 0.02) * 0.02, round(offset_mm, 1), round(exit_mm, 2))
    if key not in _cache:
        _cache[key] = flight(key[0], key[1], max(key[2], 0.05), key[3], key[4])
    T, v = _cache[key]
    # T falls as the scale rises
    return float(np.interp(-t_s, -T, v)), float(np.interp(-t_s, -T, SCALES))


def series(field):
    pts = [p.split(":") for p in field.split(",") if ":" in p]
    t = np.array([int(a) for a, _ in pts], float)
    y = np.array([int(b) for _, b in pts], float)
    keep = np.r_[True, np.diff(y) != 0]
    return t[keep], y[keep]


def pulse_middle(t, y):
    """us from the gate to the middle of the exit pulse's half-height crossings, and its width."""
    j = int(y.argmax())
    if not 0 < j < len(y) - 1:
        return None
    p = np.polyfit(t[j - 1:j + 2], y[j - 1:j + 2], 2)
    pk = np.polyval(p, -p[1] / (2 * p[0])) if p[0] < 0 else y[j]

    def cross(step):
        i = j
        while 0 <= i + step < len(y) and y[i + step] > 0.5 * pk:
            i += step
        k = i + step
        if not 0 <= k < len(y):
            return None
        return t[i] + (y[i] - 0.5 * pk) * (t[k] - t[i]) / (y[i] - y[k])

    a, b = cross(-1), cross(1)
    return (0.5 * (a + b), b - a) if a is not None and b is not None and b > a else None


def read(paths):
    """Kicks from console logs: dicts of volts, on_us, v_in, offset, t_mid (s), v_width, v_b, run."""
    out = []
    for path in paths:
        pre = fire = None
        v_full = None
        cur = None
        pend = {}
        with open(path, encoding="utf-8", errors="replace") as fh:
            for l in fh:
                m = re.search(r"bank pre-fire:\s*([\d.]+)", l)
                if m:
                    pre = float(m.group(1))
                    v_full = pre if v_full is None else max(v_full, pre)
                k = l.find("BOREX|")
                if k >= 0:
                    f = l[k:].strip().split("|")
                    pend[int(f[1])] = pulse_middle(*series(f[3]))
                    if cur is not None and cur["shot"] == int(f[1]) and pend[cur["shot"]]:
                        cur["t_mid"] = pend[cur["shot"]][0] * 1e-6
                    continue
                k = l.find("BORE|")
                if k >= 0:
                    f = l[k:].strip().split("|")
                    cur = None
                    if len(f) < 18 or f[12] == "--" or f[7] == "--" or f[17] == "--":
                        continue
                    shot = int(f[1])
                    cur = dict(run=path, shot=shot, v_in=float(f[7]), v_width=float(f[12]),
                               offset=float(f[17]) + (FACE_MM + ENTRY_MM), t_pk=float(f[10]) * 1e-6,
                               t_mid=None, volts=v_full, on_us=None, v_b=np.nan, pre=pre)
                    if pend.get(shot):
                        cur["t_mid"] = pend[shot][0] * 1e-6
                    out.append(cur)
                    continue
                m = re.search(r"on=(\d+) us .*bank_post=[\d.]+ V @\d+ms(?:\s+bank_fire=([\d.]+))?", l)
                if m and cur is not None and cur["on_us"] is None:
                    cur["on_us"] = int(m.group(1))
                    if m.group(2) and float(m.group(2)) > 1:
                        cur["volts"] = float(m.group(2))
                m = re.search(r"\[lap \d+: station B ([\d.]+) m/s", l)
                if m and cur is not None and np.isnan(cur["v_b"]):
                    cur["v_b"] = float(m.group(1))
    return [k for k in out if k["on_us"] and k["t_mid"] and k["volts"]]


def estimate(kicks, exit_mm=None):
    for k in kicks:
        k["v_transit"], k["scale"] = from_transit(k["volts"], k["on_us"], k["v_in"], k["offset"], k["t_mid"], exit_mm)
    return kicks


def fit_exit(kicks):
    """The EXIT_MM at which the two estimates agree on average (the median of their ratio is 1)."""
    lo, hi = EXIT_MM - 4.0, EXIT_MM + 4.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        estimate(kicks, mid)
        r = np.median([k["v_transit"] / k["v_width"] for k in kicks])
        lo, hi = (lo, mid) if r > 1 else (mid, hi)       # a nearer plane makes the same time a slower ball
    return 0.5 * (lo + hi)


def referee(kicks, key):
    """Share of the estimate's residual variance that station B answers to, and the residual's sd."""
    a = np.array([(k["v_in"], k[key], k["v_b"]) for k in kicks if not np.isnan(k["v_b"]) and k["v_in"] < 0.9])
    if len(a) < 12:
        return None
    vi, vo, vb = a.T
    vhat = np.polyval(np.polyfit(vi, vo, 1), vi)
    rv = vo - vhat
    core = np.abs(rv - np.median(rv)) < 0.25
    vi, vo, vb, vhat, rv = vi[core], vo[core], vb[core], vhat[core], rv[core]
    g = np.polyfit(vhat, vb, 1)
    rb = vb - np.polyval(g, vhat)
    return len(vo), rv.std(), 100 * rv.std() / vo.mean(), np.polyfit(rv, rb, 1)[0] / g[0]


def main():
    global EXIT_SHIFT_MM
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--shift", type=float, default=None, help="mm: the exit pulse's middle past the board's plane")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    kicks = read(a.logs)
    if not kicks:
        sys.exit("no kicks with a BORE and a BOREX line")
    if a.shift is not None:
        EXIT_SHIFT_MM = a.shift
    if a.fit:
        EXIT_SHIFT_MM = fit_exit(kicks) - EXIT_MM
        print("the exit pulse's middle comes with the ball %+.2f mm past the board's plane (EXIT_SHIFT_MM)" % EXIT_SHIFT_MM)
    estimate(kicks)
    if not a.quiet:
        print("  bank V   on us  offset   v_in |  transit ms | exit speed: width  transit | force scale")
        for k in kicks:
            print("  %6.2f  %5d   %+5.1f  %.3f |    %6.2f   |           %.3f   %.3f   |   %.2f"
                  % (k["volts"], k["on_us"], k["offset"], k["v_in"], k["t_mid"] * 1e3, k["v_width"], k["v_transit"], k["scale"]))
    r = np.array([k["v_transit"] / k["v_width"] for k in kicks])
    print("%d kicks: transit / width median %.3f, sd %.1f %%" % (len(r), np.median(r), 100 * r.std()))
    groups = {}
    for k, q in zip(kicks, r):
        groups.setdefault((round(k["volts"] / 2) * 2, round(k["on_us"], -2), round(k["offset"])), []).append(q)
    for g in sorted(groups):
        if len(groups[g]) >= 3:
            print("   %2d V %5d us %+d mm: transit / width %.3f (n %d)" % (g + (np.median(groups[g]), len(groups[g]))))
    for key, name in (("v_width", "pulse width "), ("v_transit", "transit time")):
        ref = referee(kicks, key)
        if ref:
            print("%s: n %d, residual %.3f m/s (%.1f %%) once entry speed is allowed for; station B answers to %.0f %% of its variance"
                  % (name, ref[0], ref[1], ref[2], 100 * ref[3]))


if __name__ == "__main__":
    main()
