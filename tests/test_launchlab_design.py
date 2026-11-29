"""launchlab.design: the as-built coil's measured numbers, and the chain's bookkeeping."""
import os

import pytest

from launchlab import design as D

pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(D.VBENCH, "pcbcoil")),
                                reason="omnimarble-vbench not checked out beside this repo")


def test_as_built_stack_matches_the_measured_coil():
    L, R, _, _, at = D.electrical(D.Stage())
    assert abs(L * 1e6 - 28.6) < 1.5            # LCR on the stack: 28.6 uH (loop fit 27.5)
    assert abs(R * 1e3 - 112.3) < 1.0           # the pulse fit's coil resistance (LCR at 1 kHz: 110.1)
    assert abs(at - 0.9 / 14) < 1e-12
    L1, _, _, _, _ = D.electrical(D.Stage(boards=1, parallel=1))
    assert abs(L1 * 1e6 - 56.2) < 3.0           # one board


def test_agrees_with_rerun_6L_on_the_as_built_coil():
    """Same force map, same fitted loop: the two must give the same kick (the chain's base case)."""
    from launchlab import models
    m = models.VbenchPCB6L(force_scale=1.0)
    for V, on, v in ((30, 1500, 0.25), (30, 500, 0.85), (50, 1500, 0.92), (40, 2000, 0.5)):
        a = m.peak(V, on, v)[1]
        b = D.stage_kick(D.Stage(bank_v=V, on_us=on), v)["dv"]
        assert abs(b / a - 1) < 0.03, (V, on, v, a, b)


def test_peak_current_per_volt():
    k = D.stage_kick(D.Stage(bank_v=30.0), 0.25)
    assert 5.5 < k["i_pk"] / 30.0 < 5.8         # bench blanks: 5.6-5.7 A/V
    assert 0 < k["heat"] < k["e_bank"]


def test_lag_and_scale_reduce_the_kick_and_chain_adds_up():
    st = D.Stage(bank_v=30.0, on_us=500.0)
    a = D.stage_kick(st, 0.9)["dv"]
    assert D.stage_kick(st, 0.9, lag_us=350.0)["dv"] < 0.8 * a
    assert abs(D.stage_kick(st, 0.9, force_scale=0.5)["dv"] / a - 0.5) < 0.05
    r = D.run([D.Stage(boards=7, parallel=7, cans=3)] * 2, 0.5)
    assert r["v_out"] > 0.5 and abs(r["e_bank"] - sum(s["e_bank"] for s in r["stages"])) < 1e-9
