"""The kicker rig's tilt in simulate_shot: a shot that climbs loses speed as a
rolling ball on that slope does, a = (5/7) g sin(theta), and none on the flat."""
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from rig_profile import load_profile                      # noqa: E402
from loop_field_solver import solver_for_profile          # noqa: E402
from simulate_rig_shot import simulate_shot               # noqa: E402


@pytest.mark.parametrize("tilt", [0.0, 4.0])
def test_coasting_on_the_slope(tilt):
    prof = load_profile(ROOT, "vbench_pcb6l")
    solver = solver_for_profile(prof, {})
    v0 = 0.9
    # a pulse too small to matter: the ball only coasts
    shot = simulate_shot(prof, solver, 5, 0.01, v0, on_time_us=10, fire_offset_mm=-20.0,
                         tilt_deg=tilt)
    x_span_m = (shot["v_in_true_mps"] ** 2 - shot["v_out_true_mps"] ** 2) / 2
    a = 5 / 7 * 9.81 * math.sin(math.radians(tilt))
    if tilt == 0.0:
        assert abs(shot["v_out_true_mps"] - v0) < 1e-3
    else:
        # deceleration implied over the run matches the rolling-ball slope value
        dist_m = x_span_m / a
        assert 0.25 < dist_m < 0.5, dist_m
        assert shot["v_out_true_mps"] < v0
