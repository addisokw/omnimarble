"""Analytic field of a coil given as ideal coaxial loops -- a drop-in solver.

The shot simulator and the impulse-map builder take any object with
field_with_grad(r_mm, z_mm, current_A) -> (Br, Bz, dBr_dr, dBr_dz, dBz_dr,
dBz_dz), fields in T and gradients in T/mm, z along the coil axis from the
coil centre. The PINN (warp_bfield_solver.WarpBFieldSolver) is trained on the
original 30-turn R15 coil only. A coil whose profile carries an explicit loop
list (`coil.loops_mm`: [[radius_mm, z_mm, weight], ...], as the R11 two-layer
coil's does) is solved here instead, with the same elliptic-integral loop
field scripts/predict_r11_coil.py uses. Gradients are central differences.

solver_for_profile(profile, params) picks the solver for a profile.
"""
import numpy as np

from predict_r11_coil import loop_field

_H_MM = 0.01


class LoopFieldSolver:
    """Coaxial ideal loops. loops_mm: iterable of (radius_mm, z_mm, weight)."""

    def __init__(self, loops_mm):
        arr = np.asarray(loops_mm, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) == 0:
            raise ValueError("loops_mm must be a non-empty list of [radius_mm, z_mm, weight]")
        self.R_m = arr[:, 0] * 1e-3
        self.z_m = arr[:, 1] * 1e-3
        self.w = arr[:, 2]
        self.n_turns = float(self.w.sum())

    def field(self, r_mm, z_mm, current_A):
        """(Br, Bz) in T at a point, for current_A through every loop."""
        r = np.array([max(float(r_mm), 1e-6) * 1e-3])
        z = np.array([float(z_mm) * 1e-3])
        br = bz = 0.0
        for R, zc, w in zip(self.R_m, self.z_m, self.w):
            a, b = loop_field(R, zc, r, z)
            br += w * float(a[0])
            bz += w * float(b[0])
        return br * current_A, bz * current_A

    def field_with_grad(self, r, z, current_A):
        h = _H_MM
        Br, Bz = self.field(r, z, current_A)
        Br_zp, Bz_zp = self.field(r, z + h, current_A)
        Br_zm, Bz_zm = self.field(r, z - h, current_A)
        r0 = max(float(r), 0.0)
        if r0 < h:
            # On axis: Br is odd in r and Bz even, so dBr/dr is the slope from
            # the axis and dBz/dr vanishes.
            Br_rp, Bz_rp = self.field(h, z, current_A)
            dBr_dr = Br_rp / h
            dBz_dr = 0.0
        else:
            Br_rp, Bz_rp = self.field(r0 + h, z, current_A)
            Br_rm, Bz_rm = self.field(r0 - h, z, current_A)
            dBr_dr = (Br_rp - Br_rm) / (2 * h)
            dBz_dr = (Bz_rp - Bz_rm) / (2 * h)
        dBr_dz = (Br_zp - Br_zm) / (2 * h)
        dBz_dz = (Bz_zp - Bz_zm) / (2 * h)
        return Br, Bz, dBr_dr, dBr_dz, dBz_dr, dBz_dz


def solver_for_profile(profile, params=None):
    """The loop solver when the profile lists loops, else the PINN."""
    loops = profile.coil.get("loops_mm")
    if loops:
        return LoopFieldSolver(loops)
    from warp_bfield_solver import WarpBFieldSolver
    if params is None:
        raise ValueError("the PINN solver needs coil params")
    return WarpBFieldSolver(params, chi_eff=3.0)
