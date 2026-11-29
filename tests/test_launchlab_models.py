"""launchlab.models wraps the existing shot models without changing their numbers."""
import os
import sys

import numpy as np
import pytest

from launchlab import models

pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(models.VBENCH, "pcbcoil")),
                                reason="omnimarble-vbench not checked out beside this repo")


def test_vbench_wrapper_reproduces_rerun_6L():
    m = models.VbenchPCB6L(force_scale=1.35)          # the scale rerun_6L itself runs with
    sys.path.insert(0, os.path.join(models.VBENCH, "pcbcoil"))
    import rerun_6L as R6
    offs = [0, 6, 12, 18]
    for V, on, v in ((30, 1500, 0.25), (30, 500, 0.85), (50, 1500, 0.92)):
        assert np.allclose(m.dv(V, on, v, offs), R6.dv(V, on * 1e-6, v, offs), rtol=0, atol=1e-12)


def test_parameters_are_restored_and_scale():
    import pcbcoil as P
    before = (P.FORCE_SCALE, P.CHI, P.BSAT)
    a = models.VbenchPCB6L(force_scale=1.0).dv(30, 1500, 0.85, [8])[0]
    b = models.VbenchPCB6L(force_scale=1.0, roll_keep=5 / 7).dv(30, 1500, 0.85, [8])[0]
    assert (P.FORCE_SCALE, P.CHI, P.BSAT) == before
    assert abs(b / a - 5 / 7) < 1e-12 and a > 0


def test_pinned_values():
    """rerun_6L's own headline numbers (pcbcoil/tt2_sweep.log, BRINGUP s10), so a change to
    either repo's model shows up here."""
    m = models.VbenchPCB6L(force_scale=1.35)
    o, d = m.peak(30, 1500, 0.25)
    assert 13.0 <= o <= 16.0 and 1.2 < d < 2.2, (o, d)
