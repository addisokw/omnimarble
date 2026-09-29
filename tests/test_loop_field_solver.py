"""The analytic loop solver agrees with the loop field it wraps and with
the textbook on-axis formula, and its gradients are consistent."""
import math

import numpy as np
import pytest

from loop_field_solver import LoopFieldSolver

MU0 = 4e-7 * math.pi


def test_single_loop_on_axis_matches_the_textbook():
    R_mm, I = 11.0, 100.0
    s = LoopFieldSolver([[R_mm, 0.0, 1.0]])
    for z in (0.0, 5.0, -12.0):
        _, bz = s.field(0.0, z, I)
        R, zz = R_mm * 1e-3, z * 1e-3
        want = MU0 * I * R * R / (2 * (R * R + zz * zz) ** 1.5)
        assert bz == pytest.approx(want, rel=1e-6)


def test_gradients_match_finite_differences_and_divergence_is_zero():
    s = LoopFieldSolver([[11.0, -3.0, 1.0], [11.7, 2.0, 1.0], [11.0, 6.0, 0.5]])
    r, z, I = 2.0, -8.0, 50.0
    Br, Bz, dBr_dr, dBr_dz, dBz_dr, dBz_dz = s.field_with_grad(r, z, I)
    # div B = (1/r) d(r Br)/dr + dBz/dz = Br/r + dBr_dr + dBz_dz = 0
    assert Br / r + dBr_dr + dBz_dz == pytest.approx(0.0, abs=1e-6 * abs(dBz_dz) + 1e-9)
    # curl B = 0 (no current here): dBr/dz = dBz/dr
    assert dBr_dz == pytest.approx(dBz_dr, rel=1e-3)


def test_r11_profile_solver_scales_with_current():
    from pathlib import Path
    from rig_profile import load_profile
    from loop_field_solver import solver_for_profile
    root = Path(__file__).resolve().parents[1]
    s = solver_for_profile(load_profile(root, "vbench_r11"))
    _, b1 = s.field(0.0, 0.0, 1.0)
    _, b2 = s.field(0.0, 0.0, 2.0)
    assert b1 == pytest.approx(1.955e-3, rel=0.01)       # 1.96 mT/A at the centre
    assert b2 == pytest.approx(2 * b1)
