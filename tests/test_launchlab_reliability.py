"""launchlab.reliability: scatter in, hit rate out -- the directions it must move in."""
import os

import pytest

from launchlab import design as D, reliability as R

pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(D.VBENCH, "pcbcoil")),
                                reason="omnimarble-vbench not checked out beside this repo")


@pytest.fixture(scope="module")
def launcher():
    return R.Launcher(40.0, 1500.0, 0.35)


def test_the_peak_is_where_the_bench_found_it(launcher):
    assert 12.0 <= launcher.peak_off <= 16.0          # +14 mm past the face (LAUNCHLAB finding 12)


def test_more_scatter_never_helps(launcher):
    a = launcher.run(launcher.peak_off, 0.3, 0.02)["in5"]
    assert launcher.run(launcher.peak_off, 1.5, 0.02)["in5"] < a
    assert launcher.run(launcher.peak_off, 0.3, 0.08)["in5"] < a


def test_a_perfect_launcher_is_perfect(launcher):
    r = launcher.run(launcher.peak_off, 0.0, 0.0, volt_sd=0.0)
    assert r["in5"] == 1.0 and r["sd"] < 1e-9


def test_firing_past_the_centre_throws_the_ball_back(launcher):
    assert launcher.run(26.0, 0.5, 0.0)["back"] > 0.5
