"""launchlab.models -- one calling convention over the shot models that already exist.

Nothing here is new physics. Two tested models predict a shot's speed gain, written at different
times with different assumptions; they disagree with each other and with the bench (bench is
0.55-0.75x the first and 1.16-1.42x the second for the same PCB coil). Before merging them, both
are put behind the same call so the same shots can be scored against each:

    m = VbenchPCB6L(force_scale=1.0, roll_keep=1.0)
    dv = m.dv(bank_v=30, on_us=1500, v_in=0.85, offset_mm=[0, 4, 8])     # m/s, per offset

`offset_mm` is the fire position: the ball's centre at gate-on, mm past the coil's entry face
(x = -22.78 + offset, coil centre at 0), as the firmware's `fireoffset` and every bench log.

VbenchPCB6L   omnimarble-vbench pcbcoil/rerun_6L.py: the as-built 14-board stack as real spiral
              rings (review_sim), the series-RLC fit to the 1500 us blanks, pcbcoil's force
              (the ball's volume integral of M d|B|/dz, chi 3, saturating at 1.8 T). A 1-D ball
              with no spin. Its FORCE_SCALE (1.35, fitted on the WOUND coils) is a parameter here.
TwinPCB6L     this repo's scripts/simulate_rig_shot.py with the vbench_pcb6l profile: explicit
              loops, the same force law averaged over the ball, translation and spin integrated
              separately (so the ball keeps 5/7 of an impulse), stations and firing as the firmware.

Parameters that are hypotheses, not facts, are constructor arguments so a fit can move them:
force_scale (1 = the physics as written), roll_keep (the share of the translational gain the
ball still has at station B: 1 = no slip loss, 5/7 = pure sliding then rolling), chi, b_sat.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
VBENCH = os.path.join(os.path.dirname(REPO), "omnimarble-vbench")
FACE_MM = 22.78


class VbenchPCB6L:
    name = "vbench"

    def __init__(self, force_scale=1.0, roll_keep=1.0, chi=3.0, b_sat=1.8, vbench=VBENCH):
        sys.path.insert(0, os.path.join(vbench, "pcbcoil"))
        import pcbcoil as P               # noqa: E402
        import rerun_6L as R6             # noqa: E402
        self.P, self.R6 = P, R6
        self.force_scale, self.roll_keep, self.chi, self.b_sat = force_scale, roll_keep, chi, b_sat

    def dv(self, bank_v, on_us, v_in, offset_mm):
        P = self.P
        keep = (P.FORCE_SCALE, P.CHI, P.BSAT)
        P.FORCE_SCALE, P.CHI, P.BSAT = self.force_scale, self.chi, self.b_sat
        try:
            out = self.R6.dv(float(bank_v), float(on_us) * 1e-6, float(v_in), np.atleast_1d(offset_mm))
        finally:
            P.FORCE_SCALE, P.CHI, P.BSAT = keep
        return self.roll_keep * out

    def peak(self, bank_v, on_us, v_in, lo=-12.0, hi=33.0, step=0.5):
        """(best offset mm, dv m/s) over the fire position."""
        offs = np.arange(lo, hi + 1e-9, step)
        d = self.dv(bank_v, on_us, v_in, offs)
        k = int(np.argmax(d))
        return float(offs[k]), float(d[k])


class TwinPCB6L:
    name = "twin"

    def __init__(self, tilt_deg=0.0, mag_tau_us=0.0):
        sys.path.insert(0, os.path.join(REPO, "scripts"))
        from simulate_rig_shot import simulate_shot          # noqa: E402
        from rig_profile import load_profile                  # noqa: E402
        from loop_field_solver import solver_for_profile      # noqa: E402
        from pathlib import Path
        self._sim = simulate_shot
        self.prof = load_profile(Path(REPO), "vbench_pcb6l")
        self.solver = solver_for_profile(self.prof, {})
        self.tilt_deg, self.mag_tau_us = tilt_deg, mag_tau_us
        self._coast = {}

    def _one(self, V, on, v, x):
        r = self._sim(self.prof, self.solver, 5, V, v, on_time_us=on, fire_offset_mm=x,
                      tilt_deg=self.tilt_deg, mag_tau_us=self.mag_tau_us)
        return float(r["dv_true_mps"])

    def dv(self, bank_v, on_us, v_in, offset_mm):
        """Coil dv: the shot's gain less the same run coasting (as scripts/pcb6l_vs_bench.py)."""
        key = round(float(v_in), 4)
        if key not in self._coast:
            self._coast[key] = self._one(0.01, 10, v_in, -20.0)
        return np.array([self._one(bank_v, on_us, v_in, -FACE_MM + float(o)) - self._coast[key]
                         for o in np.atleast_1d(offset_mm)])
