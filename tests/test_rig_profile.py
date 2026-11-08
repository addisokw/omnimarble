"""Tests for the named rig profiles and their derived circuit values.

The bank helper carries the load here. Capacitor ESR parallels as 1/n, so loop
resistance falls as cans are added and the C-sweep varies R and C together --
the failure mode vbench warns about is a model holding R fixed, which
"will attribute that to capacitance and appear to validate for the wrong
reason". These tests pin the scaling against the measured endpoints.
"""

import json
import math
from pathlib import Path

import pytest

from rig_profile import ProfileError, RigProfile, available_profiles, load_profile

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def vbench():
    return load_profile(ROOT, "vbench_v0")


@pytest.fixture(scope="module")
def legacy():
    return load_profile(ROOT, "legacy_gates_v1")


def test_both_profiles_exist_and_legacy_is_the_default():
    """The default must stay legacy until the new reference run is captured."""
    assert set(available_profiles(ROOT)) == {"legacy_gates_v1", "vbench_v0", "vbench_r11",
                                             "vbench_pcb6l"}
    doc = json.loads((ROOT / "config" / "rig_profile.json").read_text(encoding="utf-8"))
    assert doc["default_profile"] == "legacy_gates_v1"
    assert load_profile(ROOT).name == "legacy_gates_v1"


def test_legacy_defers_rather_than_duplicating(legacy):
    """Deferring to coil_params.json is what keeps the 300V fixture exact."""
    assert legacy.defers_to_coil_params
    assert legacy.sensing_mode == "gates"
    assert legacy.firing_mode == "position_cutoff"
    with pytest.raises(ProfileError):
        legacy.bank()


def test_vbench_describes_the_measured_rig(vbench):
    assert vbench.sensing_mode == "stations"
    assert vbench.firing_mode == "fixed_on_time"
    assert vbench.sensing["pitch_mm"] == pytest.approx(22.14)
    assert vbench.marble["diameter_mm"] == pytest.approx(12.7)
    assert vbench.circuit["measured"]["inductance_uH"] == pytest.approx(17.9)
    assert vbench.circuit["voltage_max_V"] == pytest.approx(55.0)


def test_bank_esr_parallels_and_loop_resistance_falls(vbench):
    """0.178 ohm at 1 can (the pulse-fit pair) -> 0.133 at 5 (measured pair).

    Every populated count comes from pulse_measured_by_cans -- the (C, R)
    pair each configuration was pinned to, kept together because splitting
    them rebuilds the inconsistency the table exists to remove. 4 and 5
    cans (2026-09-24) use R = 116 + ESR x 1.3 like 2-3 (0.136 / 0.133).
    """
    assert vbench.bank(1)["loop_resistance_ohm"] == pytest.approx(0.178, abs=1e-9)
    assert vbench.bank(2)["loop_resistance_ohm"] == pytest.approx(0.152, abs=1e-9)
    assert vbench.bank(3)["loop_resistance_ohm"] == pytest.approx(0.141, abs=1e-9)
    assert vbench.bank(4)["loop_resistance_ohm"] == pytest.approx(0.136, abs=1e-9)
    assert vbench.bank(5)["loop_resistance_ohm"] == pytest.approx(0.133, abs=1e-9)

    resistances = [vbench.bank(n)["loop_resistance_ohm"] for n in range(1, 6)]
    assert resistances == sorted(resistances, reverse=True)

    # ESR itself is exactly 1/n of the single-can value.
    for n in range(1, 6):
        assert vbench.bank(n)["esr_ohm"] == pytest.approx(0.048 / n, rel=1e-12)


def test_bank_capacitance_follows_the_measured_droop(vbench):
    """Pulse capacitance is SUB-LINEAR in can count, and that is measured.

    This test used to assert linear scaling ("cans add in parallel"), and
    linearity was wrong by 6-8%: each can carries less current as cans are
    added, so each droops less, and the per-can effective capacitance RISES
    with n (1640 -> 1753.5 -> 1783.3 across 1/2/3, trending toward the
    1883.75 uF small-signal figure). Every populated count reads the bench
    table verbatim; only counts absent from it fall back to n x 1640.
    """
    assert vbench.bank(1)["capacitance_uF"] == pytest.approx(1640.0)
    assert vbench.bank(2)["capacitance_uF"] == pytest.approx(3507.0)
    assert vbench.bank(3)["capacitance_uF"] == pytest.approx(5350.0)
    per_can = [vbench.bank(n)["capacitance_uF"] / n for n in (1, 2, 3)]
    assert per_can == sorted(per_can), "droop must shrink as cans are added"
    assert all(c < 1883.75 for c in per_can), "pulse C cannot exceed small-signal"
    # 4 and 5 cans (2026-09-24) come from the scope's charge balance at the
    # 700 us gate rather than a linear-RLC fit, so per-can values are not
    # comparable with 1-3 and are not chained into the droop ordering.
    assert vbench.bank(4)["capacitance_uF"] == pytest.approx(7137.0)
    assert vbench.bank(4)["loop_resistance_ohm"] == pytest.approx(0.136)
    assert vbench.bank(5)["capacitance_uF"] == pytest.approx(8785.0)
    assert vbench.bank(5)["loop_resistance_ohm"] == pytest.approx(0.133)
    assert len(vbench.bank_options()) == 5


def test_bank_rejects_impossible_can_counts(vbench):
    for bad in (0, 6, -1):
        with pytest.raises(ProfileError):
            vbench.bank(bad)


def test_gate_window_subtracts_the_measured_overhead(vbench):
    """The rig LOGS the clamped request but holds the gate for that minus 9us."""
    window = vbench.gate_window_us()
    assert window["on_time_us"] == pytest.approx(200.0)
    assert window["gate_us"] == pytest.approx(191.0)

    # The clamp applies to the request, and the overhead comes off afterwards.
    clamped = vbench.gate_window_us(5000.0)
    assert clamped["on_time_us"] == pytest.approx(2000.0)
    assert clamped["gate_us"] == pytest.approx(1991.0)

    # A request below the overhead cannot produce a negative window.
    assert vbench.gate_window_us(3.0)["gate_us"] == pytest.approx(0.0)


def test_stations_are_mirrored_and_clear_of_the_coil(vbench):
    specs = vbench.station_specs()
    assert set(specs) == {"A", "B"}
    # The POSITIONS mirror about the coil; the order flags do not have to.
    # A's flag was True here until the rig was rolled -- see
    # test_the_shipped_profile_matches_the_rig_as_measured.
    assert specs["A"]["channel_x_mm"] == [-x for x in
                                          reversed(specs["B"]["channel_x_mm"])]

    face_in = vbench.coil["face_in_x_mm"]
    face_out = vbench.coil["face_out_x_mm"]
    for spec in specs.values():
        assert len(spec["channel_x_mm"]) == 5
        for x in spec["channel_x_mm"]:
            assert not (face_in < x < face_out)


def test_station_a_last_channel_matches_the_fire_distance(vbench):
    """The 35mm fire distance must agree with the published channel geometry.

    Station A's channel nearest the coil is at -57.78 and the coil's entry face
    at -22.78, so the gap is exactly the 35.0mm the firmware extrapolates over.
    If these ever disagree the shot fires at the wrong place.
    """
    specs = vbench.station_specs()
    nearest = max(specs["A"]["channel_x_mm"])
    gap = vbench.coil["face_in_x_mm"] - nearest
    assert gap == pytest.approx(vbench.firing["last_channel_to_coil_mm"], abs=1e-9)


def test_channel_spacing_matches_the_declared_pitch(vbench):
    """The published positions must actually be one pitch apart."""
    pitch = vbench.sensing["pitch_mm"]
    for spec in vbench.station_specs().values():
        xs = sorted(spec["channel_x_mm"])
        gaps = [b - a for a, b in zip(xs, xs[1:])]
        for gap in gaps:
            assert gap == pytest.approx(pitch, abs=0.01)


# -- validation ---------------------------------------------------------------

def _vbench_data():
    doc = json.loads((ROOT / "config" / "rig_profile.json").read_text(encoding="utf-8"))
    return doc["profiles"]["vbench_v0"]


def test_accepts_matching_station_order_flags():
    """Matching flags are legal: the built rig measured both False.

    This assertion is inverted from what it was. The loader used to REQUIRE the
    pair to differ, reasoning that the mounts sit on opposite flanks so one
    board must be turned around. The flanks are right; the inference was not --
    mirror-image mount parts put both arrays the same way round relative to the
    track axis, and the first roll (2026-08-23) measured both stations reading
    channel-increasing WITH travel.

    Keeping a test here at all matters: the pair cannot be derived from
    geometry, so a loader that rejects a legal build is worse than one that
    checks nothing.
    """
    data = _vbench_data()
    for st in data["sensing"]["stations"].values():
        st["order_rev"] = True
    prof = load_profile(ROOT, "vbench_v0", path=_write_tmp(data))
    assert all(s["order_rev"] for s in prof.station_specs().values())


def test_the_shipped_profile_matches_the_rig_as_measured():
    """Both stations False -- see vbench firmware/config.py for the evidence."""
    prof = load_profile(ROOT, "vbench_v0")
    assert {n: s["order_rev"] for n, s in prof.station_specs().items()} == {
        "A": False, "B": False}


def test_rejects_a_channel_inside_the_coil():
    data = _vbench_data()
    data["sensing"]["stations"]["A"]["channel_x_mm"][-1] = 0.0
    with pytest.raises(ProfileError, match="inside the coil"):
        load_profile(ROOT, "vbench_v0", path=_write_tmp(data))


def test_rejects_voltage_above_the_board_invariant():
    data = _vbench_data()
    data["circuit"]["charge_voltage_V"] = 60.0
    with pytest.raises(ProfileError, match="exceeds the board invariant"):
        load_profile(ROOT, "vbench_v0", path=_write_tmp(data))


def test_rejects_unknown_profile_name():
    with pytest.raises(ProfileError, match="unknown profile"):
        load_profile(ROOT, "does_not_exist")


_TMP = []


def _write_tmp(vbench_data):
    """Write a one-profile doc to a temp file and return its path."""
    import tempfile
    handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False,
                                         encoding="utf-8")
    json.dump({"default_profile": "vbench_v0",
               "profiles": {"vbench_v0": vbench_data}}, handle)
    handle.close()
    _TMP.append(handle.name)
    return handle.name


# -- track geometry -----------------------------------------------------------

def test_ramp_rise_produces_the_quoted_release_velocity(vbench):
    """v = sqrt(g*h/0.7), not sqrt(2gh) -- a ROLLING ball puts 2/7 into spin.

    Getting this wrong by using the sliding formula would overstate the release
    speed by sqrt(1.4) = 18%, and every dv would be compared against the wrong
    approach velocity.
    """
    track = vbench.track
    h = track["ramp_rise_mm"] / 1000.0
    v_rolling = math.sqrt(9.81 * h / 0.7)
    assert v_rolling == pytest.approx(track["release_v_ideal_mps"], rel=0.005)

    v_sliding = math.sqrt(2 * 9.81 * h)
    assert v_sliding / v_rolling == pytest.approx(math.sqrt(1.4), rel=1e-6)


def test_measurement_zone_is_flat_across_both_stations(vbench):
    """A slope through a station would put the ball under acceleration and the
    least-squares fit would stop measuring what it thinks it measures."""
    lo, hi = vbench.track["flat_zone_x_mm"]
    for spec in vbench.station_specs().values():
        for x in spec["channel_x_mm"]:
            assert lo <= x <= hi, f"channel at {x} is outside the flat zone"


def test_ball_clears_both_bores(vbench):
    """The ball must fit the track bore and the coil bore with real clearance."""
    diameter = vbench.marble["diameter_mm"]
    assert vbench.track["track_bore_mm"] > diameter
    assert vbench.coil["bore_radius_mm"] * 2 > diameter
    # The coil bore is the looser of the two, so the ball sits lower in it --
    # which is why the rig offsets the coil axis rather than mounting the two
    # concentric.
    assert vbench.coil["bore_radius_mm"] * 2 > vbench.track["track_bore_mm"]


def test_coil_winding_sits_inside_the_former_faces(vbench):
    """The winding spans +/-15mm but the flanged former faces are at +/-22.78.

    That 7.78mm overhang is why "fire at the coil mouth" is ambiguous, and why
    the rig's entry-face fire point is short of the impulse optimum.
    """
    half_winding = vbench.coil["length_mm"] / 2.0
    assert vbench.coil["face_in_x_mm"] == pytest.approx(-vbench.coil["face_out_x_mm"])
    assert abs(vbench.coil["face_in_x_mm"]) > half_winding
    overhang = abs(vbench.coil["face_in_x_mm"]) - half_winding
    assert overhang == pytest.approx(7.78, abs=0.01)


def test_stations_are_symmetric_about_the_coil(vbench):
    specs = vbench.station_specs()
    a = sorted(specs["A"]["channel_x_mm"])
    b = sorted(specs["B"]["channel_x_mm"])
    assert a == pytest.approx([-x for x in reversed(b)])


def test_station_separation_matches_the_bench_figure(vbench):
    """204mm between station centres -- the distance over which vbench flags an
    unmeasured rolling-resistance systematic of order 10% of dv."""
    specs = vbench.station_specs()
    centres = [sum(s["channel_x_mm"]) / len(s["channel_x_mm"]) for s in specs.values()]
    assert abs(centres[1] - centres[0]) == pytest.approx(204.12, abs=0.5)

def test_freewheel_tau_override(vbench):
    """The scope-fitted tail tau outranks the L/R_coil construction.

    tau ~275 us was fitted from three measured-current marble points and is
    corroborated by the 10 V capture's total loop R (80 mohm) -- which the
    107 mohm 'coil' figure cannot fit under. bank() must express it as the
    equivalent freewheel resistance so the diode-drop term keeps working.
    """
    b = vbench.bank(3)
    tau_us = b["inductance_uH"] * 1e-6 / b["freewheel_resistance_ohm"] * 1e6
    assert tau_us == pytest.approx(275.0, rel=0.01)


# -- sustain: return leg and track losses -----------------------------------------

def test_firing_return_carries_the_firmware_return_constants(vbench):
    """SENSOR_B_FIRST_TO_COIL_MM, the empirical trim (the predictor was
    falsified 2026-09-25), the manual offset and the bank release policy --
    all imported from firmware/config.py, never typed here."""
    fr = vbench.firing_return
    assert fr["trigger_station"] == vbench.sensing["station_out"] == "B"
    assert fr["last_channel_to_coil_mm"] == pytest.approx(35.0)
    assert fr["coil_face_x_mm"] == pytest.approx(22.78)
    assert fr["trim_k_mm_mps"] == pytest.approx(1.7)
    assert fr["trim_gate_mm_per_us"] == pytest.approx(-0.004)
    assert fr["trim_gate_ref_us"] == pytest.approx(700.0)
    assert fr["trim_max_mm"] == pytest.approx(16.0)
    assert fr["manual_offset_mm"] == pytest.approx(0.0)
    pol = fr["sustain"]
    assert pol["recharge_frac"] == pytest.approx(0.96)
    assert pol["floor_frac"] == pytest.approx(0.60)
    assert pol["max_shots"] == 30 and pol["max_seconds"] == pytest.approx(120.0)
    # B's coil-nearest channel to the B-side face agrees with the geometry,
    # as A's does on the forward leg
    specs = vbench.station_specs()
    nearest = min(specs["B"]["channel_x_mm"])
    assert nearest - vbench.coil["face_out_x_mm"] == pytest.approx(
        fr["last_channel_to_coil_mm"], abs=1e-9)


def test_track_losses_embed_the_fitted_table_with_its_hash(vbench):
    import hashlib
    losses = vbench.track_losses
    assert losses["schema"] == "track_losses_v1"
    src = ROOT / losses["source"]["path"]
    assert src.exists()
    assert hashlib.sha256(src.read_bytes()).hexdigest() == losses["source"]["sha256"]
    table = json.loads(src.read_text(encoding="utf-8"))
    for key in ("flat", "b_side", "far", "entry", "ramp_angle_deg", "meta"):
        assert losses[key] == table[key], key
    # and the twin reads the embedded section directly
    from sustain_model import TrackLosses
    embedded = TrackLosses.from_dict(losses)
    on_disk = TrackLosses.load(src)
    assert embedded.to_dict() == on_disk.to_dict()
    assert embedded.b_side.x_from == pytest.approx(57.78)     # station B, not the coil face
    assert embedded.flat.k == pytest.approx(0.742, abs=0.001)


def test_loss_modes_and_physx_damping_defaults(vbench):
    assert vbench.loss_mode == "fitted"
    assert vbench.ramp_mode == "physx"
    assert vbench.physx_damping("fitted") == (0.0, 0.0)
    lin, ang = vbench.physx_damping("physx")
    # matched to a0 + k v^2 at the cycle speed 0.2 m/s
    flat = vbench.track_losses["flat"]
    v = vbench.track_losses["physx_damping"]["physx"]["matched_at_mps"]
    assert lin == pytest.approx((flat["a0_mps2"] + flat["k_per_m"] * v * v) / v, abs=1e-3)
    assert ang == 0.0
    assert vbench.track_losses["rolling_inertia_factor"] == pytest.approx(1.4)


def test_legacy_profile_has_no_sustain_sections(legacy):
    assert legacy.firing_return == {}
    assert legacy.track_losses == {}
    assert legacy.loss_mode == "physx" and legacy.ramp_mode == "physx"
    assert legacy.physx_damping() == (0.01, 0.05)     # the pre-sustain hardcoded values


def test_importer_regenerates_the_shipped_profile_exactly():
    """The profile is generated, never hand-edited: build_profile must
    reproduce what is committed (import_rig_geometry.py --check)."""
    import importlib
    vbench_dir = ROOT.parent / "omnimarble-vbench"
    if not (vbench_dir / "firmware" / "config.py").exists():
        pytest.skip("sibling omnimarble-vbench checkout not present")
    importer = importlib.import_module("import_rig_geometry")
    assert importer.build_profile(vbench_dir) == _vbench_data()


def test_pcb6l_profile_carries_the_stack():
    """vbench_pcb6l: 14 parallel boards x 6 layers x 8 rings, weights summing to
    the stack's ~43 effective turns, the PCB6L blank fit, a declared tail, and
    the U-rig's flat track (no tilt) unless a caller says otherwise."""
    p = load_profile(ROOT, "vbench_pcb6l")
    loops = p.coil["loops_mm"]
    assert len(loops) == 14 * 6 * 8
    assert abs(sum(l[2] for l in loops) - 7.2 * 6) < 1e-3
    zs = [l[1] for l in loops]
    assert abs(max(zs) + min(zs)) < 1e-3 and 16.0 < max(zs) - min(zs) < 17.15
    assert all(8.45 < l[0] < 15.05 for l in loops)
    b = p.bank(5)
    assert b["capacitance_uF"] == 8370.0 and abs(b["loop_resistance_ohm"] - 0.1413) < 1e-9
    assert p.circuit["measured"]["inductance_uH"] == 27.5
    assert p.track.get("tilt_deg", 0.0) == 0.0


def test_r11_profile_carries_the_new_coil():
    """vbench_r11: the R11 two-layer coil as an explicit loop list, the fitted
    5-can loop constants, measured retention and the declared tail."""
    r11 = load_profile(ROOT, "vbench_r11")
    loops = r11.coil["loops_mm"]
    assert len(loops) == 60
    assert sum(w for _, _, w in loops) == pytest.approx(59.5)
    zs = [z for _, z, w in loops for _ in [0]]
    assert min(zs) == pytest.approx(-15.2585, abs=1e-3)
    b = r11.bank(5)
    assert b["capacitance_uF"] == pytest.approx(8720.0)
    assert b["loop_resistance_ohm"] == pytest.approx(0.1889)
    assert b["inductance_uH"] == pytest.approx(49.1)
    assert b["inductance_uH"] * 1e-6 / b["freewheel_resistance_ohm"] * 1e6 == pytest.approx(360.0)
    ret = r11.circuit["pulse_measured_by_cans"]["5"]["retention_by_gate_us"]
    assert ret == {"700": 0.735, "1500": 0.438}
