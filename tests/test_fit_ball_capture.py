"""fit_ball_capture: the RLC fit and the position/coupling inversion."""
import numpy as np
import pytest

import fit_ball_capture as F
import predict_r11_coil as P


def _write_trace(path, L, R, C, v0=30.0, noise=8.0, seed=1):
    rng = np.random.default_rng(seed)
    t_us = np.arange(-3500.0, 3500.0, 2.5)
    t0 = -400.0
    i = F.rlc_current(t_us - t0, L, R, C, v0)
    i[(t_us - t0) > 1500.0] = 0.0          # the shunt sees nothing after the cut
    i = i + rng.normal(0, noise, size=i.size)
    v = np.full_like(t_us, v0)
    with open(path, "w") as f:
        f.write("t_s,i_A,v_bank_V\n")
        for a, b, c in zip(t_us * 1e-6, i, v):
            f.write("%.7e,%.4f,%.3f\n" % (a, b, c))


def test_rlc_fit_recovers_L_from_a_noisy_trace(tmp_path):
    p = tmp_path / "blank.csv"
    _write_trace(p, 50.0, 188.0, 8.6)
    free = F.fit_capture(str(p))
    assert free["L"] == pytest.approx(50.0, rel=0.05)
    held = F.fit_capture(str(p), {"R": 188.0, "C": 8.6})
    assert held["L"] == pytest.approx(50.0, abs=2 * held["eL"] + 0.3)
    assert held["rms"] == pytest.approx(8.0, rel=0.15)


def test_ball_adds_inductance_the_fit_sees(tmp_path):
    b, s = tmp_path / "blank.csv", tmp_path / "ball.csv"
    _write_trace(b, 50.0, 188.0, 8.6, seed=2)
    _write_trace(s, 58.0, 188.0, 8.6, seed=3)
    lb = F.fit_capture(str(b), {"R": 188.0, "C": 8.6})["L"]
    ls = F.fit_capture(str(s), {"R": 188.0, "C": 8.6})["L"]
    assert ls - lb == pytest.approx(8.0, abs=2.0)


def test_model_dL_rises_toward_the_coil_centre():
    loops = P.loops_new()
    vals = [F.marble_dL_uH(loops, z) for z in (-30, -20, -15, -10, -5)]
    assert all(b > a for a, b in zip(vals, vals[1:]))
    assert F.marble_dL_uH(loops, -17.0) == pytest.approx(2.7, rel=0.05)


def test_shift_and_scale_recovered_from_synthetic_points():
    loops = P.loops_new()
    s_true, k_true = 6.0, 1.2
    pts = []
    for off in (0.0, 3.0, 9.0):
        dl = k_true * F.marble_dL_uH(loops, F.x_assumed(off) + s_true)
        pts.append((off, dl, 0.05))
    s, k, _ = F.fit_shift_scale(pts, loops)
    assert s == pytest.approx(s_true, abs=0.3)
    assert k == pytest.approx(k_true, rel=0.03)
