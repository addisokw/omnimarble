"""Preregistered expectations for the two-layer R11 coil (59.5 turns).

    uv run python scripts/predict_r11_coil.py            # tables to stdout
    uv run python scripts/predict_r11_coil.py --json out.json

Written 2026-09-27, BEFORE any capture or shot with the new coil exists.
Everything here is computed from the as-designed turn positions
(jig/coil_winder_2layer.scad), the coil's measured L and R (44.1 uH,
164.5 mohm at 1 kHz), and constants measured on the OLD coil. One number is
calibrated, on the old coil only: the ratio of measured to modelled kick at
400 and 700 us (the gates where the old model already hit). It is carried to
the new coil unchanged. Nothing is fitted to new-coil data.

Model, same for both coils so the comparison is like for like:

  circuit   series RLC through the gate (bank C_pulse, loop R, coil L), then
            a freewheel through the diode: L di/dt = -(R_fw i + Vf).
            Old coil: R_fw from the fitted tail tau = 275 us. New coil: the
            same freewheel path plus the coil resistance difference.
  field     ideal coaxial loops at the as-built positions (elliptic
            integrals, off-axis), half turn weighted 0.5.
  force     linear magnetisable sphere (M = 3H, chi_eff 3) integrated over
            the WHOLE ball: F_z = (3 / 2 mu0) * surface integral |B|^2 n_z dA.
            The new coil's winding radius (11 mm) is not large against the
            ball radius (6.35 mm), so the point-dipole value is not used.
  motion    the ball rolls: dv/dt = F / (7/5 m). It starts at the delivered
            position with v_in and moves during the pulse.
"""
import argparse
import json
import math

import numpy as np
from scipy.special import ellipe, ellipk

MU0 = 4e-7 * math.pi

# ---- ball ----
A_BALL = 6.35e-3
M_BALL = 8.50e-3              # measured 2026-08-25
V_IN = 0.25                   # m/s, the Layer A reference speed

# ---- bank, 5 cans (vbench firmware/config.py) ----
C_5CAN = 8785e-6              # BANK_5CAN_UF_PULSE
C_BANK = [C_5CAN]             # replaced by the capture fit in main()
R_LOOP_5CAN_OLD = 0.133       # LOOP_R_MOHM_PULSE_5CAN, with the OLD coil
VF_DIODE = 0.5

# ---- coils ----
OLD = dict(name="R15 1-layer (old)", L=17.9e-6, R_coil=0.107, tau_fw=275e-6)
NEW = dict(name="R11 2-layer (new)", L=44.1e-6, R_coil=0.1645, tau_fw=None)

# delivered position = fire target - 3.2 mm (bench capture and twin both
# put a +9 shot at ~-17.0 for a -13.78 target)
FACE_X = 22.78
DELIVER_SHIFT = -3.2


def loops_old():
    p = 30 / 29
    return [(15.0e-3, (k - 14.5) * p * 1e-3, 1.0) for k in range(30)]


def loops_new():
    p = 30 / 29
    z1, mid = 7.524, 45.565 / 2
    out = [(11.0e-3, (z1 + k * p - mid) * 1e-3, 1.0) for k in range(30)]
    r2 = 11.6995e-3
    out.append((r2, (z1 + 29.5 * p - mid) * 1e-3, 1.0))
    out += [(r2, (z1 + (k + 0.5) * p - mid) * 1e-3, 1.0) for k in range(1, 29)]
    out.append((r2, (z1 + 0.5 * p - mid) * 1e-3, 0.5))
    return out


def loop_field(R, zc, r, z):
    """Br, Bz per amp of one loop (radius R at axial zc) at (r, z), metres."""
    r = np.maximum(r, 1e-9)
    dz = z - zc
    q = (R + r) ** 2 + dz ** 2
    m = 4 * R * r / q
    K, E = ellipk(m), ellipe(m)
    d = (R - r) ** 2 + dz ** 2
    bz = MU0 / (2 * np.pi) / np.sqrt(q) * (K + (R * R - r * r - dz * dz) / d * E)
    br = MU0 / (2 * np.pi * r) * dz / np.sqrt(q) * (-K + (R * R + r * r + dz * dz) / d * E)
    return br, bz


def coil_field(loops, r, z):
    br = np.zeros_like(r, dtype=float)
    bz = np.zeros_like(r, dtype=float)
    for R, zc, w in loops:
        a, b = loop_field(R, zc, r, z)
        br += w * a
        bz += w * b
    return br, bz


def force_per_amp2(loops, z0, n=64):
    """Axial force per A^2 on the ball centred on the axis at z0 (metres)."""
    th, wt = np.polynomial.legendre.leggauss(n)
    th = (th + 1) * math.pi / 2
    wt = wt * math.pi / 2
    r = A_BALL * np.sin(th)
    z = z0 + A_BALL * np.cos(th)
    br, bz = coil_field(loops, r, z)
    b2 = br * br + bz * bz
    integ = np.sum(wt * b2 * np.cos(th) * np.sin(th))
    return 3 / (2 * MU0) * 2 * math.pi * A_BALL ** 2 * integ


def force_table(loops, zs):
    return np.array([force_per_amp2(loops, z) for z in zs])


def field_centre_per_amp(loops, z0):
    _, bz = coil_field(loops, np.array([0.0]), np.array([z0]))
    return float(bz[0])


def discharge(coil, v0, gate, r_loop, dt=1e-6, t_max=6e-3, c_bank=None):
    """Current trace i(t) through the gate and the freewheel tail."""
    L = coil["L"]
    r_fw = coil["R_fw"]
    C = c_bank or C_BANK[0]
    i, vc, t = 0.0, v0, 0.0
    ts, is_ = [], []
    while t < t_max:
        if t < gate:
            di = (vc - r_loop * i) / L
            dvc = -i / C
            # midpoint step
            i_m = i + di * dt / 2
            vc_m = vc + dvc * dt / 2
            i += (vc_m - r_loop * i_m) / L * dt
            vc += -i_m / C * dt
        else:
            if i <= 0:
                break
            i_m = i - (r_fw * i + VF_DIODE) / L * dt / 2
            i -= (r_fw * i_m + VF_DIODE) / L * dt
            i = max(i, 0.0)
        t += dt
        ts.append(t)
        is_.append(i)
    return np.array(ts), np.array(is_), vc


def shot(coil, loops_ftab, v0, gate, x_deliver_mm, r_loop, v_in=V_IN):
    zs, ftab = loops_ftab
    ts, is_, v_after = discharge(coil, v0, gate, r_loop)
    dt = ts[1] - ts[0]
    x = x_deliver_mm * 1e-3
    v = v_in
    for i in is_:
        f = np.interp(x, zs, ftab) * i * i
        v += f / (1.4 * M_BALL) * dt
        x += v * dt
    gated = ts <= gate
    return dict(
        i_pk=float(is_.max()), t_pk_us=float(ts[is_.argmax()] * 1e6),
        i_cut=float(is_[gated][-1]) if gated.any() else 0.0,
        v_after=float(v_after),
        i2_gated=float(np.sum(is_[gated] ** 2) * dt),
        i2_total=float(np.sum(is_ ** 2) * dt),
        tail_ms=float((ts[-1] - gate) * 1e3),
        dv=float(v - v_in),
        coil_joules=float(np.sum(is_ ** 2) * dt * coil["R_coil"]),
    )


def main():
    global R_LOOP_5CAN_OLD
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    OLD["R_fw"] = OLD["L"] / OLD["tau_fw"]
    d_r = NEW["R_coil"] - OLD["R_coil"]
    NEW["R_fw"] = OLD["R_fw"] + d_r
    NEW["tau_fw"] = NEW["L"] / NEW["R_fw"]

    # Circuit calibration on the OLD coil's four 5-can captures at 49.8 V:
    # fit loop R and C to I_pk, I(cut) and the bank voltage after the gate.
    from scipy.optimize import least_squares
    cap = {400: (314, 39.2), 700: (272, 30.3), 1000: (197, 23.4), 1500: (125, 15.4)}
    ipk_meas = 328.0

    def resid(x):
        r, c = x
        res = []
        for g, (ic, va) in cap.items():
            ts, is_, vaft = discharge(OLD, 49.8, g * 1e-6, r, dt=2e-6, c_bank=c)
            gated = ts <= g * 1e-6
            res += [(is_[gated][-1] - ic) / 20.0, (vaft - va) / 2.0]
        ts, is_, _ = discharge(OLD, 49.8, 1500e-6, r, dt=2e-6, c_bank=c)
        res.append((is_.max() - ipk_meas) / 10.0)
        return res
    fit = least_squares(resid, [R_LOOP_5CAN_OLD, C_5CAN], x_scale=[0.02, 1e-3])
    r_old, c_fit = fit.x
    C_BANK[0] = c_fit
    print(f"circuit fit to the old coil's 5-can captures: loop R {r_old*1e3:.1f} mohm, "
          f"C {c_fit*1e6:.0f} uF (config: 133 mohm, 8785 uF)")
    R_LOOP_5CAN_OLD = r_old
    r_loop_new = r_old + d_r

    zs = np.linspace(-45e-3, 0.0, 451)
    ft_old = (zs, force_table(loops_old(), zs))
    ft_new = (zs, force_table(loops_new(), zs))
    out = {"inputs": {
        "C_uF": C_5CAN * 1e6, "R_loop_old": R_LOOP_5CAN_OLD, "R_loop_new": r_loop_new,
        "L_old_uH": OLD["L"] * 1e6, "L_new_uH": NEW["L"] * 1e6,
        "tau_fw_old_us": OLD["tau_fw"] * 1e6, "tau_fw_new_us": NEW["tau_fw"] * 1e6}}
    print(f"loop R: old {R_LOOP_5CAN_OLD*1e3:.1f} mohm, new {r_loop_new*1e3:.1f} mohm; "
          f"freewheel tau: old {OLD['tau_fw']*1e6:.0f} us, new {NEW['tau_fw']*1e6:.0f} us")

    # ---- 1. circuit check against the old coil's 5-can captures (49.8 V) ----
    meas = {400: (314, 39.2), 700: (272, 30.3), 1000: (197, 23.4), 1500: (125, 15.4)}
    print("\nOLD coil, 5 cans, 49.8 V: model vs capture")
    print(" gate   I_pk   I(cut) meas   V after meas")
    for g, (ic, va) in meas.items():
        s = shot(OLD, ft_old, 49.8, g * 1e-6, -17.0, R_LOOP_5CAN_OLD)
        print(f" {g:5d}  {s['i_pk']:5.0f}  {s['i_cut']:5.0f} {ic:4d}   {s['v_after']:5.1f} {va:5.1f}")

    # ---- 2. kick calibration on the old coil (Layer A, +9, v_in 0.25) ----
    meas_dv = {400: 0.1527, 700: 0.2583, 1000: 0.3557, 1500: 0.4640}
    print("\nOLD coil kick, +9 (delivered -17.0), v_in 0.25, 49.8 V")
    raw = {}
    for g, m in meas_dv.items():
        raw[g] = shot(OLD, ft_old, 49.8, g * 1e-6, -17.0, R_LOOP_5CAN_OLD)["dv"]
    cal = (meas_dv[400] / raw[400] + meas_dv[700] / raw[700]) / 2
    for g, m in meas_dv.items():
        print(f" {g:5d} us: model {raw[g]*1e3:6.1f}  x cal -> {raw[g]*cal*1e3:6.1f}   "
              f"measured {m*1e3:6.1f}  ratio {m/(raw[g]*cal):.2f}")
    print(f" calibration (mean of 400/700 measured/model): {cal:.3f}")
    out["calibration"] = cal

    # ---- 3. geometry comparison ----
    print("\nfield at the coil centre, per amp: old "
          f"{field_centre_per_amp(loops_old(), 0)*1e3:.3f} mT/A, new "
          f"{field_centre_per_amp(loops_new(), 0)*1e3:.3f} mT/A")
    k_old = ft_old[1]
    k_new = ft_new[1]
    print(f"peak force per A^2: old {k_old.max()*1e6:.1f} uN/A^2 at "
          f"{zs[k_old.argmax()]*1e3:.1f} mm; new {k_new.max()*1e6:.1f} uN/A^2 at "
          f"{zs[k_new.argmax()]*1e3:.1f} mm")

    # ---- 4. new coil: voltage sweep, blanks and +9 kicks ----
    volts = [10, 20, 30, 40, 49.6]
    gates = [700, 1500]
    print("\nNEW coil, 5 cans. Blanks (what the J6 shunt sees) and +9 kick at v_in 0.25")
    print(" V      gate  I_pk  t_pk   I(cut) V_after  intI2dt(shunt)  tail  dv(+9)  dv/V^2   B_centre_pk  coil J")
    rows = []
    for g in gates:
        for v in volts:
            s = shot(NEW, ft_new, v, g * 1e-6, -17.0, r_loop_new)
            dv = s["dv"] * cal
            bpk = field_centre_per_amp(loops_new(), -17.0e-3) * s["i_pk"]
            row = dict(V=v, gate_us=g, **s, dv_cal=dv, b_ball_centre_T=bpk)
            rows.append(row)
            print(f" {v:5.1f} {g:5d}  {s['i_pk']:4.0f}  {s['t_pk_us']:4.0f}  {s['i_cut']:5.0f}  "
                  f"{s['v_after']:5.1f}   {s['i2_gated']:7.2f}        {s['tail_ms']:4.2f}  "
                  f"{dv*1e3:5.0f}   {dv*1e3/v**2:.4f}    {bpk*1e3:5.0f} mT    {s['coil_joules']:.2f}")
    out["sweep"] = rows

    # old coil at the same settings, for the ratio
    print("\nNEW / OLD kick at the same bank voltage and gate (+9, v_in 0.25)")
    ratio_rows = []
    for g in gates:
        for v in (30, 49.6):
            o = shot(OLD, ft_old, v, g * 1e-6, -17.0, R_LOOP_5CAN_OLD)["dv"]
            n = shot(NEW, ft_new, v, g * 1e-6, -17.0, r_loop_new)["dv"]
            print(f" {v:5.1f} V {g:5d} us: new/old {n/o:.2f}")
            ratio_rows.append(dict(V=v, gate_us=g, ratio=n / o))
    out["new_over_old"] = ratio_rows

    # ---- 5. fire-position curve, new vs old, 1500 us, 30 and 49.6 V ----
    offsets = [-3, 0, 3, 6, 9, 12, 15, 18]
    print("\nfire-position curve (fire offset -> delivered x = -22.78 + off - 3.2), dv x cal, mm/s")
    print(" off  x_del   new@30V  new@49.6V   old@49.6V")
    fp = []
    for off in offsets:
        xd = -FACE_X + off + DELIVER_SHIFT
        n30 = shot(NEW, ft_new, 30, 1500e-6, xd, r_loop_new)["dv"] * cal
        n50 = shot(NEW, ft_new, 49.6, 1500e-6, xd, r_loop_new)["dv"] * cal
        o50 = shot(OLD, ft_old, 49.6, 1500e-6, xd, R_LOOP_5CAN_OLD)["dv"] * cal
        print(f" {off:+3d}  {xd:6.2f}   {n30*1e3:6.0f}   {n50*1e3:6.0f}     {o50*1e3:6.0f}")
        fp.append(dict(offset=off, x_delivered=xd, new_30V=n30, new_49V=n50, old_49V=o50))
    out["fire_position_1500us"] = fp

    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
