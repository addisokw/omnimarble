"""Where is the ball when the pulse fires? Read it off the capture's inductance.

    uv run python scripts/fit_ball_capture.py \\
        --blank data/captures/scope_r11_5can_30v_1500.csv \\
                data/captures/scope_r11_5can_30v_1500_b2.csv ... \\
        --ball 9=data/captures/scope_r11_5can_ball_p9_30v_1500.csv \\
               0=data/captures/scope_r11_5can_ball_p0_30v_1500.csv

A steel ball inside the coil raises the loop's inductance by dL(x), which
depends steeply on where it is. Fit a series RLC (t0, L, R, C) to the gated
current of each BLANK; take the blanks' mean R and C as the loop; refit each
BALL shot with R and C held and only (t0, L) free. dL = L_ball - L_blank.

The model's dL(x) is the same linear magnetisable ball (M = 3H) the force
uses, integrated over the whole ball: dL = (3 / mu0) * volume integral of
|B per amp|^2 (predict_r11_coil.py's loop field). With two or more offsets
the delivered position shift s (common to all offsets) and a coupling scale
k are fitted jointly: dL_meas(off) = k * dL_model(x_assumed(off) + s), with
x_assumed = -22.78 + offset - 3.2 (the delivery every model has assumed).

Established 2026-09-27 on the R11 coil at 30 V / 1500 us: blank L 50.05 +-
0.38 uH (5 blanks), dL 8.6 / 8.1 uH at +9, 2.4 uH at 0 -> s ~ +7.7 mm,
k ~ 1.15 (docs/PREDICTION_R11_COIL.md).

The ball's motion adds an effective resistance v dL/dx (< 1 mohm here,
against a ~188 mohm loop), which is neglected.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predict_r11_coil as P  # noqa: E402

FACE_X_MM = 22.78
DELIVER_SHIFT_MM = -3.2


def load_capture(path):
    """(t_us, i_A with the pre-trigger offset removed, rest bank voltage)."""
    d = np.genfromtxt(path, delimiter=",", skip_header=1, comments="#")
    t, i, v = d[:, 0] * 1e6, d[:, 1], d[:, 2]
    i = i - np.median(i[:300])
    return t, i, float(np.median(v[:300]))


def rlc_current(s_us, L_uH, R_mohm, C_mF, v0):
    """Series RLC from rest, current in A, s in us after switch-on."""
    s = np.asarray(s_us, dtype=float) * 1e-6
    L, R, C = L_uH * 1e-6, R_mohm * 1e-3, C_mF * 1e-3
    a, w0 = R / (2 * L), 1 / math.sqrt(L * C)
    out = np.zeros_like(s)
    m = s > 0
    if abs(a - w0) < 1e-6 * w0:
        out[m] = v0 / L * s[m] * np.exp(-a * s[m])
    elif a > w0:
        b = math.sqrt(a * a - w0 * w0)
        out[m] = v0 / (L * b) * np.exp(-a * s[m]) * np.sinh(b * s[m])
    else:
        b = math.sqrt(w0 * w0 - a * a)
        out[m] = v0 / (L * b) * np.exp(-a * s[m]) * np.sin(b * s[m])
    return out


def fit_capture(path, fixed=None, gate_us=1500.0, guess=(44.0, 180.0, 9.0)):
    """Fit (t0, L[, R, C]) to the gated current. Units: us, uH, mohm, mF."""
    t, i, v0 = load_capture(path)
    # Onset from a 20-sample moving average, so a single noise spike above
    # 20 A before the pulse cannot be taken for switch-on.
    smooth = np.convolve(i, np.ones(20) / 20, mode="same")
    k = np.where(smooth > 20)[0][0]
    t_on = t[k] - 35.0
    m = (t > t_on + 15) & (t < t_on + gate_us - 60)
    names = ["t0", "L"] if fixed else ["t0", "L", "R", "C"]
    x0 = [t_on, guess[0]] if fixed else [t_on, *guess]

    def res(x):
        p = dict(fixed or {})
        p.update(zip(names, x))
        return rlc_current(t[m] - p["t0"], p["L"], p["R"], p["C"], v0) - i[m]

    # Physical bounds keep the search out of L, C <= 0 (math domain errors).
    lo = {"t0": t_on - 100.0, "L": 5.0, "R": 20.0, "C": 1.0}
    hi = {"t0": t_on + 100.0, "L": 200.0, "R": 1000.0, "C": 30.0}
    r = least_squares(res, x0, bounds=([lo[n] for n in names], [hi[n] for n in names]))
    p = dict(fixed or {})
    p.update(zip(names, r.x))
    cov = np.linalg.pinv(r.jac.T @ r.jac) * np.mean(r.fun ** 2)
    p["eL"] = float(np.sqrt(np.diag(cov))[names.index("L")])
    p["rms"] = float(np.sqrt(np.mean(r.fun ** 2)))
    p["v0"] = v0
    return p


def marble_dL_uH(loops, z_mm, nr=40, nth=48):
    """Model dL of the ball centred on the axis at z (coil-centre frame)."""
    a = P.A_BALL
    rr, wr = np.polynomial.legendre.leggauss(nr)
    rr, wr = (rr + 1) / 2 * a, wr / 2 * a
    th, wt = np.polynomial.legendre.leggauss(nth)
    th, wt = (th + 1) * math.pi / 2, wt * math.pi / 2
    R, TH = np.meshgrid(rr, th, indexing="ij")
    W = np.outer(wr, wt)
    r = R * np.sin(TH)
    z = z_mm * 1e-3 + R * np.cos(TH)
    br, bz = P.coil_field(loops, r.ravel(), z.ravel())
    b2 = (br ** 2 + bz ** 2).reshape(r.shape)
    return float(3 / P.MU0 * np.sum(W * b2 * R ** 2 * np.sin(TH)) * 2 * math.pi * 1e6)


def x_assumed(offset_mm):
    return -FACE_X_MM + offset_mm + DELIVER_SHIFT_MM


def fit_shift_scale(points, loops):
    """points: [(offset_mm, dL_uH, err_uH)]. Returns (s, k, cov) or (None, k,
    None) with one point (only k at s = 0 is then defined)."""
    zs = np.arange(-40.0, 0.01, 0.25)
    table = np.array([marble_dL_uH(loops, z) for z in zs])

    def model(off, s):
        return np.interp(x_assumed(off) + s, zs, table)

    offs = np.array([p[0] for p in points])
    dls = np.array([p[1] for p in points])
    errs = np.array([p[2] for p in points])
    if len(points) == 1:
        return None, float(dls[0] / model(offs[0], 0.0)), None

    def res(x):
        s, k = x
        return (k * model(offs, s) - dls) / errs

    r = least_squares(res, [0.0, 1.0])
    cov = np.linalg.pinv(r.jac.T @ r.jac)
    return float(r.x[0]), float(r.x[1]), cov


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--blank", nargs="+", required=True, help="blank capture CSVs")
    ap.add_argument("--ball", nargs="+", default=[], help="OFFSET=path ball-shot CSVs")
    ap.add_argument("--coil", choices=["new", "old"], default="new")
    ap.add_argument("--gate", type=float, default=1500.0)
    args = ap.parse_args(argv)
    loops = P.loops_new() if args.coil == "new" else P.loops_old()

    blanks = [fit_capture(f, gate_us=args.gate) for f in args.blank]
    Rm = float(np.mean([b["R"] for b in blanks]))
    Cm = float(np.mean([b["C"] for b in blanks]))
    held = [fit_capture(f, {"R": Rm, "C": Cm}, gate_us=args.gate) for f in args.blank]
    Lb = np.array([h["L"] for h in held])
    Lb_mean = float(Lb.mean())
    Lb_sem = float(Lb.std(ddof=1) / math.sqrt(len(Lb))) if len(Lb) > 1 else held[0]["eL"]
    print("blanks: R %.1f mohm, C %.2f mF (means of free fits); L with R, C held:"
          % (Rm, Cm))
    for f, h in zip(args.blank, held):
        print("  %-50s L %.2f +- %.2f uH  rms %.1f A" % (Path(f).name, h["L"], h["eL"], h["rms"]))
    print("  mean L %.2f uH, sem %.2f" % (Lb_mean, Lb_sem))

    points = []
    for spec in args.ball:
        off_s, path = spec.split("=", 1)
        off = float(off_s)
        b = fit_capture(path, {"R": Rm, "C": Cm}, gate_us=args.gate)
        dl = b["L"] - Lb_mean
        err = math.hypot(b["eL"], Lb_sem)
        points.append((off, dl, err))
        print("ball %+g: L %.2f +- %.2f -> dL %.2f +- %.2f uH (model at the assumed "
              "x %.1f: %.2f)" % (off, b["L"], b["eL"], dl, err, x_assumed(off),
                                 marble_dL_uH(loops, x_assumed(off))))
    if points:
        s, k, cov = fit_shift_scale(points, loops)
        if s is None:
            print("one offset: coupling k = %.2f at the assumed position" % k)
        else:
            es, ek = np.sqrt(np.diag(cov))
            print("joint fit: ball %+.1f +- %.1f mm further in than assumed, "
                  "coupling k = %.2f +- %.2f" % (s, es, k, ek))
    return 0


if __name__ == "__main__":
    sys.exit(main())
