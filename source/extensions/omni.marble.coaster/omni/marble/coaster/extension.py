"""Marble Coaster Extension — RLC capacitor discharge coilgun physics.

PhysX-native force application via apply_force_at_pos + PINN B-field inference.

torch and physicsnemo are installed into Kit's Python at startup via
omni.kit.pipapi.  They are imported lazily in on_startup(), not at module level.
"""

import csv
import json
import math
import sys
import time
from pathlib import Path

import carb
import carb._carb
import carb.settings
import omni.ext
import omni.kit.app
import omni.kit.commands
import omni.kit.pipapi
import omni.physx
import omni.timeline
import omni.ui as ui
import omni.usd
from omni.physx.scripts.utils import get_physx_simulation_interface
from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils

from .coil_physics import (
    COPPER_SPECIFIC_HEAT,
    COPPER_TEMP_COEFF,
    MU_0_MM,
    CoilPhysics,
    gate_crossed,
)
from .coil_sensing import (
    FiringController,
    VirtualStation,
    crossing_from_velocity_us,
    interpolate_crossing_us,
)
from .rig_profile import ProfileError, load_profile
from .sustain_loop import (SustainLoop, SustainSettings, choose_manual_dt,
                           write_records_csv)

# Late-bound after pipapi install in on_startup()
torch = None
pinn_loader = None
# scripts/sustain_model.py (pure Python): the fitted track-loss laws and the
# bank recharge model the 1-D twin runs on. Bound once scripts/ is on sys.path.
sustain_model = None

# CUDA build installed into Kit's Python. Kept in step with the project's
# own .venv (pyproject/uv.lock) so Kit and the headless scripts run the
# PINN on the same torch.
TORCH_CUDA_VERSION = "2.10.0+cu128"
TORCHVISION_CUDA_VERSION = "0.25.0+cu128"  # the pairing for torch 2.10.x


def _find_project_root() -> Path:
    """Walk up from this file to the omnimarble project root.

    The extension lives at <root>/source/extensions/.../coaster/extension.py;
    the root is identified by config/coil_params.json so the extension works
    from any checkout location.
    """
    for parent in Path(__file__).resolve().parents:
        if (parent / "config" / "coil_params.json").exists():
            return parent
    raise RuntimeError(
        "omnimarble project root not found above extension "
        "(expected config/coil_params.json in an ancestor directory)"
    )


OMNIMARBLE_PROJECT = _find_project_root()
SCRIPTS_DIR = OMNIMARBLE_PROJECT / "scripts"
USD_DIR = OMNIMARBLE_PROJECT / "usd"
SCENE_PATH = USD_DIR / "marble_coaster_scene.usda"
# Built from the bench rig's own CAD by scripts/setup_rig_scene.py.
RIG_SCENE_PATH = USD_DIR / "rig_scene.usda"
# rig_geometry.json datums: the ball-centre line, and the coil axis riding
# 0.300mm above the track axis so the ball's centre height is continuous.
RIG_BALL_CENTRE_Y = 13.0159
RIG_COIL_AXIS_Z = 9.9893
# Manual stepping: wall-clock budget per app frame (ms), overridable with
# /exts/omni.marble.coaster/manualFrameBudgetMs. Affects responsiveness only --
# every step is a fixed dt, so the result cannot depend on it. A fixed batch
# of 2000 steps took ~0.6-2.5 s per frame and froze the GUI.
MANUAL_FRAME_BUDGET_MS = 40.0
MANUAL_STEPS_PER_FRAME = 2000       # hard cap per frame
# Adaptive manual stepping: the fine dt (manualStepUs, 20 us) is only needed
# while the coil can act -- from FINE_LEAD before a planned fire until the
# freewheel current is gone. Everywhere else the ball is rolling on the
# track, which PhysX resolves at 1 ms (its own default is ~17 ms). Station
# crossings are back-extrapolated from the ball's velocity, so they keep
# microsecond timing at the coarse step. manualCoarseStepUs <= manualStepUs
# (e.g. 0) turns this off and restores fixed stepping.
MANUAL_COARSE_STEP_US = 1000.0
MANUAL_FINE_LEAD_MS = 2.0
# Also fine within this distance of either coil face (+-former/2): the joint
# between the printed side piece and the coil barrel, and the bore-entry dip,
# cost the ball more at 250 us-1 ms steps than at 20 us (PhysX contact at a
# mesh joint is step-size dependent), which walked the loop down to a stall.
MANUAL_FINE_BAND_MM = 8.0
# And for this long after each shot: the kicked ball SLIDES for ~45 ms until
# friction brings it back to rolling (the 5/7 transfer), and PhysX loses more
# of the kick in that slide at coarse steps (~0.01 m/s per kick at 1 ms).
MANUAL_SETTLE_MS = 60.0
PINN_CHECKPOINT = OMNIMARBLE_PROJECT / "models" / "pinn_checkpoint" / "pinn_best.pt"
TRAJECTORY_DIR = OMNIMARBLE_PROJECT / "results" / "trajectories"

TRAJ_COLUMNS = (
    "t_s", "x_mm", "y_mm", "z_mm", "z_along_mm", "r_mm",
    "vx_mm_s", "vy_mm_s", "vz_mm_s", "vel_axial_mm_s",
    "current_A", "V_cap_V", "F_z_mN", "F_r_mN", "Bz_T",
    "wire_temp_C", "triggered", "pulse_cut",
)

SETTINGS_BASE = "/exts/omni.marble.coaster"


def _import_sustain_model():
    """Bind scripts/sustain_model.py (pure Python, no torch) lazily."""
    global sustain_model
    if sustain_model is None:
        if str(SCRIPTS_DIR) not in sys.path:
            sys.path.insert(0, str(SCRIPTS_DIR))
        # sustain_model imports coil_sensing by its bare name (it is shared
        # with the scripts, which see this package directory on sys.path
        # through tests/conftest.py); give Kit the same view.
        _pkg_dir = str(Path(__file__).resolve().parent)
        if _pkg_dir not in sys.path:
            sys.path.insert(0, _pkg_dir)
        import sustain_model as _sm
        sustain_model = _sm
    return sustain_model


def _setting_flag(settings, key):
    """True/False/None for a boolean setting, read as a STRING.

    carb's get_as_bool returns False for a missing key, so "unset" and
    "explicitly false" are indistinguishable through it; get_as_string gives
    "" when unset, which is the distinction needed for defaults.
    """
    raw = (settings.get_as_string(f"{SETTINGS_BASE}/{key}") or "").strip().lower()
    if raw in ("true", "1", "yes"):
        return True
    if raw in ("false", "0", "no"):
        return False
    return None


def _setting_float(settings, key, default):
    """A float setting, or `default` when unset (0 reads as unset in carb)."""
    val = settings.get_as_float(f"{SETTINGS_BASE}/{key}")
    return float(val) if val else default


def _setting_str(settings, key, default):
    val = (settings.get_as_string(f"{SETTINGS_BASE}/{key}") or "").strip()
    return val or default


class CoilParams(CoilPhysics):
    """Coil parameters read from config/coil_params.json, overridable via extension settings.

    All physics (derived geometry, winding, inductance, RLC regime) lives in
    the pure-Python CoilPhysics base class; this subclass only handles the
    JSON/carb-settings resolution and Kit logging.
    """

    def __init__(self):
        settings = carb.settings.get_settings()
        base = "/exts/omni.marble.coaster"

        # Load JSON config as primary source of truth
        config_path = OMNIMARBLE_PROJECT / "config" / "coil_params.json"
        cfg = {}
        if config_path.exists():
            try:
                cfg = json.loads(config_path.read_text())
            except Exception:
                carb.log_warn(f"[CoilParams] Failed to read {config_path}, using extension defaults")

        def _get(setting_path, json_key, default):
            """Read from JSON config first, fall back to carb settings, then default.

            JSON is the source of truth. Carb settings only matter for fields
            not present in JSON (or when overridden at runtime via UI).
            """
            if json_key in cfg:
                return cfg[json_key]
            val = settings.get_as_float(f"{base}/{setting_path}")
            if val is not None:
                return val
            return default

        switch_type = settings.get_as_string(f"{base}/coil/switchType") or cfg.get("switch_type", "MOSFET")
        has_flyback_diode = settings.get_as_bool(f"{base}/coil/hasFlybackDiode")
        if has_flyback_diode is None:
            has_flyback_diode = cfg.get("has_flyback_diode", True)

        # IR break-beam gate positions along coil axis, relative to coil center (mm).
        json_gates = cfg.get("gate_positions", {})
        gates = {
            "vel_in_1":  json_gates.get("vel_in_1",  settings.get_as_float(f"{base}/gates/velIn1") or -60.0),
            "vel_in_2":  json_gates.get("vel_in_2",  settings.get_as_float(f"{base}/gates/velIn2") or -40.0),
            "entry":     json_gates.get("entry",      settings.get_as_float(f"{base}/gates/entry") or -20.0),
            "cutoff":    json_gates.get("cutoff",     settings.get_as_float(f"{base}/gates/cutoff") or 5.0),
            "vel_out_1": json_gates.get("vel_out_1",  settings.get_as_float(f"{base}/gates/velOut1") or 60.0),
            "vel_out_2": json_gates.get("vel_out_2",  settings.get_as_float(f"{base}/gates/velOut2") or 120.0),
        }

        super().__init__(
            inner_radius=_get("coil/innerRadius", "inner_radius_mm", 12.0),
            outer_radius=_get("coil/outerRadius", "outer_radius_mm", 18.0),
            length=_get("coil/length", "length_mm", 30.0),
            num_turns=int(_get("coil/numTurns", "num_turns", 30)),
            wire_diameter=_get("coil/wireDiameter", "wire_diameter_mm", 0.8),
            insulation_thickness=_get("coil/insulationThickness", "insulation_thickness_mm", 0.035),
            capacitance_uF=_get("coil/capacitance", "capacitance_uF", 470.0),
            charge_voltage=_get("coil/chargeVoltage", "charge_voltage_V", 50.0),
            esr=_get("coil/esr", "esr_ohm", 0.01),
            wiring_resistance=_get("coil/wiringResistance", "wiring_resistance_ohm", 0.02),
            switch_type=switch_type,
            has_flyback_diode=has_flyback_diode,
            marble_radius=_get("marble/radius", "marble_radius_mm", 5.0),
            chi_eff=_get("marble/chiEff", "marble_chi_eff", 3.0),
            B_sat=_get("marble/saturationT", "marble_saturation_T", 1.8),
            conductivity=_get("marble/conductivity", "marble_conductivity_S_per_m", 6e6),
            ambient_temp=_get("environment/ambientTemperature", "ambient_temperature_C", 20.0),
            gates=gates,
        )

        carb.log_info(f"[CoilParams] Gates: {self.gates}")
        carb.log_info(f"[CoilParams] RLC: {self.regime}, zeta={self.zeta:.4f}, "
                      f"I_peak={self.peak_current:.1f}A, E={self.stored_energy:.1f}J")

    def log_specs(self):
        """Log full coil specs to console."""
        carb.log_warn(
            f"[COIL SPECS] "
            f"Turns={self.num_turns} | "
            f"R_inner={self.inner_radius}mm R_outer={self.outer_radius}mm L_coil={self.length}mm | "
            f"Wire={self.wire_diameter}mm ({self.num_layers}layer) | "
            f"Cap={self.capacitance_uF}uF @ {self.charge_voltage}V | "
            f"E={self.stored_energy:.2f}J | "
            f"R_dc={self.R_dc:.4f}ohm R_total={self.R_total:.4f}ohm | "
            f"L_ind={self.inductance_uH:.2f}uH | "
            f"RLC: {self.regime} zeta={self.zeta:.4f} | "
            f"I_peak={self.peak_current:.1f}A | "
            f"chi_eff={self.chi_eff} B_sat={self.B_sat}T | "
            f"Gates: {self.gates}"
        )


class PINNForceComputer:
    """Computes EM force using PINN B-field inference with saturation and eddy currents."""

    def __init__(self, params: CoilParams, pinn_model, device):
        self.params = params
        self.model = pinn_model
        self.device = device
        # Check if model was trained with B/I normalization
        self._current_normalized = bool(
            getattr(pinn_model, 'current_normalized', torch.tensor(False)).item()
        )

    def _pinn_field_with_grad(self, r: float, z: float, current: float) -> tuple:
        """PINN forward pass with autograd gradients via the shared loader.

        Returns (B_r, B_z, dBr_dr, dBr_dz, dBz_dr, dBz_dz).
        """
        p = self.params
        return pinn_loader.predict_point_with_grad(
            self.model, r, z, current, float(p.num_turns), p.R_mean, p.length,
            self._current_normalized, self.device,
        )

    def compute_force(self, r: float, z: float, current: float,
                      prev_B: float = 0.0, dt: float = 0.0,
                      vel_axial: float = 0.0) -> tuple:
        """Compute (F_r, F_z, Bz) in (mN, mN, T) from a single PINN graph build.

        Returning Bz lets the per-step loop log the field without a second
        forward pass. `prev_B` and `dt` are accepted for call compatibility and
        no longer used: eddy drag is computed from dB/dz, not from a
        step-differenced dB/dt (see rlc_circuit.eddy_braking_force).
        """
        p = self.params

        Br, Bz, dBr_dr, dBr_dz, dBz_dr, dBz_dz = self._pinn_field_with_grad(r, z, current)

        # F = (chi_eff * V / mu_0) * (B.grad)B, with the susceptibility capped
        # so the magnetisation cannot exceed saturation:
        #     chi_used = min(chi_eff, B_sat/|B|)
        # which is continuous at chi_eff*|B| = B_sat and needs no branch. The
        # previous saturated branch computed M_sat = B_sat/mu_0 then multiplied
        # by mu_0 again -- low by ~796x -- and switched on a different
        # criterion from the one where the branches meet, so the force jumped
        # ~800x at the threshold. The sign is already carried by (B.grad)B.
        chi_used = min(p.chi_eff, p.B_sat / max(abs(Bz), 1e-12))
        prefactor = chi_used * p.V_marble / MU_0_MM
        F_r = prefactor * (Br * dBr_dr + Bz * dBr_dz)
        F_z = prefactor * (Br * dBz_dr + Bz * dBz_dz)

        # Motional eddy drag, from dB/dz so it does not depend on the step size.
        # ~0.07% of the drive at this rig's operating point.
        if abs(vel_axial) > 1e-6:
            r_m = p.marble_radius * 1e-3
            V_m3 = p.V_marble * 1e-9
            F_eddy_N = (p.conductivity * V_m3 * r_m ** 2 / 20.0) \
                * abs(vel_axial * 1e-3) * (dBz_dz * 1e3) ** 2
            F_z -= math.copysign(F_eddy_N * 1000.0, vel_axial)

        return float(F_r), float(F_z), float(Bz)


class MarbleCoasterExtension(omni.ext.IExt):
    """Main extension class — manages scene, UI, and physics stepping."""

    def on_startup(self, ext_id):
        carb.log_info("[omni.marble.coaster] Starting up (PhysX-native + PINN)")

        # Install torch + physicsnemo into Kit's Python via pipapi (cached after first run)
        self._install_ml_deps()

        # Which physical rig this run is imitating. Defaults to the file's
        # default_profile (legacy), so the committed 300V reference trajectory
        # keeps reproducing unless the profile is changed deliberately.
        self._profile = None
        profile_name = carb.settings.get_settings().get_as_string(
            "/exts/omni.marble.coaster/rigProfile") or None
        try:
            self._profile = load_profile(OMNIMARBLE_PROJECT, profile_name)
        except ProfileError as ex:
            carb.log_error(f"[RIG] Could not load rig profile: {ex}")

        # PhysX interface, for reading the marble pose per physics step rather
        # than from the render-decoupled USD stage. Off switch:
        #   --/exts/omni.marble.coaster/usePhysxPose=false
        # which restores the old USD read (and its 32ms staleness) -- needed to
        # reproduce trajectories captured before this was fixed.
        self._physx = None
        self._prev_marble_pos = None
        # Manual stepping: drive PhysX ourselves instead of letting the
        # timeline batch substeps. Default ON for station (rig) profiles, whose
        # 191us pulse the timeline cannot resolve; opt-in otherwise.
        self._manual_active = False
        self._manual_time = 0.0
        self._stage_update_node = None
        self._scene_path_id = None
        settings_now = carb.settings.get_settings()
        self._manual_dt = float(
            settings_now.get_as_float("/exts/omni.marble.coaster/manualStepUs")
            or 20.0) * 1e-6
        coarse_us = settings_now.get("/exts/omni.marble.coaster/manualCoarseStepUs")
        self._manual_coarse_dt = float(
            MANUAL_COARSE_STEP_US if coarse_us is None else coarse_us) * 1e-6
        self._manual_fine_lead_s = float(
            settings_now.get_as_float("/exts/omni.marble.coaster/manualFineLeadMs")
            or MANUAL_FINE_LEAD_MS) * 1e-3
        self._manual_fine_band_mm = float(
            settings_now.get_as_float("/exts/omni.marble.coaster/manualFineBandMm")
            or MANUAL_FINE_BAND_MM)
        self._manual_settle_s = float(
            settings_now.get_as_float("/exts/omni.marble.coaster/manualSettleMs")
            or MANUAL_SETTLE_MS) * 1e-3
        self._manual_fine_until = -1.0
        self._manual_n_fine = 0
        self._manual_n_coarse = 0
        self._manual_budget_s = float(
            settings_now.get_as_float("/exts/omni.marble.coaster/manualFrameBudgetMs")
            or MANUAL_FRAME_BUDGET_MS) * 1e-3
        # Read as a STRING, not a bool. carb's get_as_bool returns False for a
        # missing key rather than None, so "unset" and "explicitly false" are
        # indistinguishable through it -- the same trap that makes the
        # hardcoded defaults in CoilParams._get dead code. get_as_string gives
        # "" when unset, which is the distinction we actually need here.
        manual_setting = (settings_now.get_as_string(
            "/exts/omni.marble.coaster/manualStepping") or "").strip().lower()
        self._use_physx_pose = carb.settings.get_settings().get_as_bool(
            "/exts/omni.marble.coaster/usePhysxPose") is not False
        try:
            self._physx = omni.physx.get_physx_interface()
        except Exception as ex:                           # noqa: BLE001
            carb.log_warn(f"[PHYSX] interface unavailable ({ex}); "
                          f"marble pose will come from USD and lag the step")

        self._params = CoilParams()

        is_rig = (self._profile is not None
                  and self._profile.sensing_mode == "stations")
        if manual_setting in ("true", "1", "yes"):
            self._manual_stepping = True
        elif manual_setting in ("false", "0", "no"):
            self._manual_stepping = False
        else:
            self._manual_stepping = is_rig    # unset: on for the rig
        if is_rig:
            self._apply_rig_circuit()

        # Sustain mode (off by default: single-shot behaviour is unchanged)
        # and the track-loss model. Both come from the rig profile and can be
        # overridden per run:
        #   --/exts/omni.marble.coaster/sustain=true
        #   --/exts/omni.marble.coaster/sustainOnTimeUs=1500
        #   --/exts/omni.marble.coaster/sustainMaxShots=30
        #   --/exts/omni.marble.coaster/sustainMaxSeconds=120
        #   --/exts/omni.marble.coaster/sustainPsuAmps=1.0
        #   --/exts/omni.marble.coaster/sustainPsuVolts=49.6
        #   --/exts/omni.marble.coaster/sustainChargeROhm=22
        #   --/exts/omni.marble.coaster/sustainRetOffsetMm=0   (manual, on top of the trim)
        #   --/exts/omni.marble.coaster/trackLossMode=fitted|physx
        #   --/exts/omni.marble.coaster/trackRampMode=physx|fitted
        self._sustain_cfg = None
        self._losses = None
        self._loss_mode = "physx"
        self._ramp_mode = "physx"
        self._rolling_factor = 1.0
        if is_rig:
            self._read_loss_settings(settings_now)
            self._sustain_cfg = self._read_sustain_settings(settings_now)

        # Load PINN model (required — fail loudly if missing)
        self._pinn_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._pinn_model = self._load_pinn()
        self._em = PINNForceComputer(self._params, self._pinn_model, self._pinn_device)
        carb.log_warn(f"[PINN] Loaded on {self._pinn_device}, checkpoint: {PINN_CHECKPOINT}")

        # Simulation state
        self._triggered = False
        self._trigger_time = 0.0
        self._sim_time = 0.0
        self._coil_position = [0, 30, 0]
        self._coil_axis = [0, 1, 0]

        # RLC circuit state (coupled ODE)
        self._circuit_I = 0.0
        self._circuit_Q_cap = self._params.capacitance_uF * 1e-6 * self._params.charge_voltage
        self._wire_temp = self._params.ambient_temp
        self._prev_B = 0.0
        self._pulse_cut = False
        self._pulse_cut_time = 0.0
        self._I_at_cut = 0.0

        # PhysX force API (initialized on simulation start when stage is available)
        self._physx_sim = None
        self._stage_id = None
        self._marble_prim_id = None

        # IR gate state
        self._init_gate_state()

        # Trajectory recording (one row per physics step, written on stop)
        self._traj_rows = []

        # PhysX callback
        self._physx_sub = None

        self._build_ui()

        # Scripted autorun for reproducible launch-artifact runs:
        #   omnimarble.kit.bat --/exts/omni.marble.coaster/autorun=true
        #                      --/exts/omni.marble.coaster/autorunVoltage=300
        # Drives load scene -> configure PhysX -> (voltage override) ->
        # start -> stop after the exit gates fire (or a max sim time),
        # then quits unless autorunKeepOpen=true.
        settings = carb.settings.get_settings()
        self._update_sub = None
        if settings.get_as_bool("/exts/omni.marble.coaster/autorun"):
            self._autorun_voltage = settings.get_as_float(
                "/exts/omni.marble.coaster/autorunVoltage") or 0.0
            # A sustain run is bounded by its own clock; the sim-time cap is
            # only a backstop above it.
            default_max_s = (self._sustain_cfg.max_seconds + 5.0
                             if self._sustain_cfg is not None else 12.0)
            self._autorun_max_sim_s = settings.get_as_float(
                "/exts/omni.marble.coaster/autorunMaxSimSeconds") or default_max_s
            self._autorun_quit = settings.get_as_bool(
                "/exts/omni.marble.coaster/autorunKeepOpen") is not True
            self._autorun_state = "warmup"
            self._autorun_frames = 0
            self._autorun_settle_frames = 0
            self._update_sub = (
                omni.kit.app.get_app().get_update_event_stream()
                .create_subscription_to_pop(self._on_autorun_update,
                                            name="omni.marble.coaster autorun")
            )
            carb.log_warn(f"[AUTORUN] Enabled: V="
                          f"{self._autorun_voltage or 'config default'}, "
                          f"max sim time {self._autorun_max_sim_s}s")

    def _on_autorun_update(self, _event):
        try:
            self._autorun_step()
        except Exception as ex:
            carb.log_error(f"[AUTORUN] Failed: {ex}")
            self._autorun_state = "done"
            self._update_sub = None
            if self._autorun_quit:
                    omni.kit.app.get_app().post_quit(1)

    def _autorun_step(self):
        self._autorun_frames += 1
        state = self._autorun_state

        if state == "warmup":
            # Let the app finish initializing before touching the stage
            if self._autorun_frames >= 60:
                carb.log_warn("[AUTORUN] Loading scene")
                self._load_scene()
                self._autorun_state = "scene_loading"

        elif state == "scene_loading":
            stage = omni.usd.get_context().get_stage()
            if stage and stage.GetPrimAtPath("/World/Marble"):
                self._configure_physx()
                if self._autorun_voltage > 0:
                    self._params.charge_voltage = self._autorun_voltage
                    self._params.recompute_derived()
                    if getattr(self, "_voltage_field", None):
                        self._voltage_field.model.set_value(self._autorun_voltage)
                    self._em = PINNForceComputer(
                        self._params, self._pinn_model, self._pinn_device)
                    carb.log_warn(
                        f"[AUTORUN] Voltage override: {self._autorun_voltage:.0f}V "
                        f"(I_peak={self._params.peak_current:.0f}A, "
                        f"E={self._params.stored_energy:.1f}J, "
                        f"regime={self._params.regime})")
                self._autorun_settle_frames = self._autorun_frames + 30
                self._autorun_state = "settle"

        elif state == "settle":
            if self._autorun_frames >= self._autorun_settle_frames:
                carb.log_warn("[AUTORUN] Starting simulation")
                self._frame_viewport_on_track()
                self._start_simulation()
                self._autorun_state = "running"

        elif state == "running":
            # Under manual stepping nothing advances the simulation but us.
            # Batched per frame so the UI stays responsive; the batch size only
            # affects responsiveness, never the result, because each step is a
            # fixed dt regardless of how much wall time the frame took. That
            # independence from wall clock is the other half of what manual
            # stepping buys.
            if self._manual_active:
                self._manual_step_batch(MANUAL_STEPS_PER_FRAME,
                                        budget_s=self._manual_budget_s)

            done = self._sim_time >= self._autorun_max_sim_s
            # Stop shortly after the last exit gate fires so the CSV
            # captures the measured exit velocity plus some coast
            t_out2 = self._gate_times.get("vel_out_2")
            if t_out2 is not None and self._sim_time > t_out2 + 0.5:
                done = True
            # Sustain: the loop's own shot budget / clock / death ends it.
            if self._sustain is not None and self._sustain.finished:
                done = True
            if done:
                carb.log_warn(f"[AUTORUN] Stopping at sim_time={self._sim_time:.2f}s")
                self._stop_simulation()
                self._autorun_state = "done"
                self._update_sub = None
                carb.log_warn("[AUTORUN] Complete")
                if self._autorun_quit:
                            omni.kit.app.get_app().post_quit(0)

    @staticmethod
    def _install_ml_deps():
        """Install torch and physicsnemo into Kit Python via omni.kit.pipapi.

        Packages are cached after the first install — subsequent launches skip
        the download.  We bind the module-level ``torch`` and ``pinn_loader``
        sentinels so the rest of the extension can use them normally.
        pinn_loader imports torch/physicsnemo at module level, so it MUST be
        imported only after pipapi has installed them.
        """
        global torch, pinn_loader

        carb.log_warn("[PINN] Installing torch (first launch may take a few minutes)…")
        # Pin the +cu128 build explicitly. Given a bare "torch" and only an
        # --extra-index-url, pip is free to prefer the newer CPU-only wheel
        # PyPI ships for Windows, which silently drops the PINN onto the CPU.
        # The local-version tag exists only on the PyTorch index, so the pin
        # forces the CUDA build while PyPI stays available for torch's deps.
        omni.kit.pipapi.install(
            f"torch=={TORCH_CUDA_VERSION}",
            extra_args=[
                "--index-url", "https://download.pytorch.org/whl/cu128",
                "--extra-index-url", "https://pypi.org/simple",
            ],
        )
        # physicsnemo imports timm, which imports torchvision. Pin the matching
        # +cu128 build first — otherwise physicsnemo's own resolution pulls a
        # PyPI torchvision built against a different torch and the import
        # chain dies with ModuleNotFoundError deep inside timm.
        omni.kit.pipapi.install(
            f"torchvision=={TORCHVISION_CUDA_VERSION}",
            module="torchvision",
            extra_args=[
                "--index-url", "https://download.pytorch.org/whl/cu128",
                "--extra-index-url", "https://pypi.org/simple",
            ],
        )
        carb.log_warn("[PINN] Installing nvidia-physicsnemo…")
        omni.kit.pipapi.install("nvidia-physicsnemo", module="physicsnemo")

        import torch as _torch
        torch = _torch

        # Shared loader from the project's scripts directory (single source
        # of truth for checkpoint I/O across Kit and headless pipelines)
        if str(SCRIPTS_DIR) not in sys.path:
            sys.path.insert(0, str(SCRIPTS_DIR))
        # sustain_model imports coil_sensing by its bare name (it is shared
        # with the scripts, which see this package directory on sys.path
        # through tests/conftest.py); give Kit the same view.
        _pkg_dir = str(Path(__file__).resolve().parent)
        if _pkg_dir not in sys.path:
            sys.path.insert(0, _pkg_dir)
        import pinn_loader as _pinn_loader
        pinn_loader = _pinn_loader

        carb.log_warn(f"[PINN] torch {torch.__version__} (CUDA {torch.version.cuda}), physicsnemo ready")

        # pipapi skips the install when the module already imports, so a
        # stale CPU-only wheel survives every relaunch. Say so loudly rather
        # than quietly running the PINN ~an order of magnitude slower.
        if not torch.cuda.is_available():
            carb.log_error(
                f"[PINN] torch {torch.__version__} has no CUDA support — the PINN "
                f"will run on the CPU. Expected {TORCH_CUDA_VERSION}. Remove the "
                f"stale torch from Kit's pip env "
                f"(%LOCALAPPDATA%\\ov\\data\\Kit\\omnimarble\\1.0\\pip3-envs) "
                f"and relaunch to reinstall the CUDA build."
            )

    def _load_pinn(self) -> "torch.nn.Module":
        """Load the trained PINN checkpoint via the shared loader."""
        model, current_normalized, metadata = pinn_loader.load_model_from_checkpoint(
            PINN_CHECKPOINT, self._pinn_device,
        )
        self._pinn_metadata = metadata
        carb.log_warn(f"[PINN] Checkpoint step={metadata['step']}, "
                      f"current_normalized={current_normalized}, "
                      f"derived_b={metadata['derived_b']}")
        return model

    def _apply_rig_circuit(self):
        """Replace the config-derived circuit and marble with the rig's.

        Selected by can count: bank ESR parallels as 1/n, so adding cans moves
        loop resistance as well as capacitance and the C-sweep varies both
        together. Treating R as fixed would attribute that shift to capacitance
        and appear to validate for the wrong reason.
        """
        settings = carb.settings.get_settings()
        cans = int(settings.get_as_int("/exts/omni.marble.coaster/rigCans") or 0)
        bank = self._profile.bank(cans or None)

        p = self._params
        p.capacitance_uF = bank["capacitance_uF"]
        p.charge_voltage = self._profile.circuit["charge_voltage_V"]
        p.marble_radius = self._profile.marble["radius_mm"]
        p.recompute_derived()
        p.apply_measured(inductance_uH=bank["inductance_uH"],
                         total_resistance_ohm=bank["loop_resistance_ohm"],
                         coil_resistance_ohm=bank["freewheel_resistance_ohm"])
        # ^ the third argument was missing, so the Kit tail decayed with the
        # geometry-derived R_freewheel guess and never saw the profile's value
        # -- including the scope-fitted tau=275us override the scripts already
        # honour. The comment at the freewheel branch claimed the coil loop;
        # only this line makes that claim true.

        # The rig's ball mass is stated upstream, not derived from radius --
        # and it is ASSUMED steel rather than weighed. dv scales directly with
        # it, so carry the stated value and say where it came from.
        mass_kg = self._profile.marble.get("mass_kg")
        if mass_kg is not None:
            p.marble_mass_kg = float(mass_kg)

        v_max = self._profile.circuit.get("voltage_max_V")
        if v_max and p.charge_voltage > v_max:
            carb.log_error(
                f"[RIG] charge voltage {p.charge_voltage}V exceeds the {v_max}V "
                f"board invariant")

        carb.log_warn(
            f"[RIG] {bank['cans']} can(s): C={bank['capacitance_uF']:.0f}uF, "
            f"L={p.inductance_uH:.1f}uH ({p.L_source}), "
            f"R_loop={p.R_total*1000:.0f}mOhm ({p.R_source}), "
            f"zeta={p.zeta:.3f} {p.regime}, I_peak={p.peak_current:.0f}A")
        carb.log_warn(
            f"[RIG] Marble {p.marble_radius*2:.1f}mm, "
            f"{p.marble_mass_kg*1000:.2f}g"
            + (" (ASSUMED steel, not weighed)"
               if self._profile.marble.get("mass_is_assumed") else ""))

    def _read_loss_settings(self, settings):
        """The fitted loss table from the profile, and which mode carries it."""
        losses_doc = self._profile.track_losses
        if losses_doc:
            sm = _import_sustain_model()
            self._losses = sm.TrackLosses.from_dict(losses_doc)
            self._rolling_factor = float(losses_doc.get("rolling_inertia_factor", 1.4))
        self._loss_mode = _setting_str(settings, "trackLossMode", self._profile.loss_mode)
        self._ramp_mode = _setting_str(settings, "trackRampMode", self._profile.ramp_mode)
        if self._loss_mode not in ("fitted", "physx") or self._ramp_mode not in ("fitted", "physx"):
            carb.log_error(f"[LOSS] unknown mode {self._loss_mode!r}/{self._ramp_mode!r}; "
                           f"using physx/physx")
            self._loss_mode = self._ramp_mode = "physx"
        if self._losses is None and "fitted" in (self._loss_mode, self._ramp_mode):
            carb.log_error("[LOSS] profile carries no track.losses table -- regenerate "
                           "it with scripts/import_rig_geometry.py; falling back to physx")
            self._loss_mode = self._ramp_mode = "physx"
        if self._losses is not None:
            f = self._losses.flat
            b = self._losses.b_side
            src = losses_doc.get("source", {})
            carb.log_warn(
                f"[LOSS] flat {self._loss_mode}: a0={f.a0:.4f} m/s2 k={f.k:.3f}/m; "
                f"B-side excess g={b.g:.3f} k={b.k:.2f} on [{b.x_from:.1f},{b.x_to:.1f}] "
                f"toward -x; ramps {self._ramp_mode} (far alpha {self._losses.far.alpha:.3f}, "
                f"entry alpha {self._losses.entry.alpha:.3f}); "
                f"table {src.get('path', '?')} sha {str(src.get('sha256', '?'))[:12]}")

    def _read_sustain_settings(self, settings):
        """SustainSettings from the run's settings, or None when sustain is off."""
        if _setting_flag(settings, "sustain") is not True:
            return None
        fr = self._profile.firing_return
        if not fr:
            carb.log_error("[SUSTAIN] profile has no firing_return section -- regenerate "
                           "it with scripts/import_rig_geometry.py; sustain OFF")
            return None
        pol = fr.get("sustain", {})
        cans = int(settings.get_as_int(f"{SETTINGS_BASE}/rigCans") or 0) \
            or int(self._profile.circuit.get("cans_populated", 1))
        ret_offset = settings.get_as_float(f"{SETTINGS_BASE}/sustainRetOffsetMm")
        cfg = SustainSettings(
            cans=cans,
            on_time_us=_setting_float(settings, "sustainOnTimeUs",
                                      float(self._profile.firing.get("on_time_us", 200.0))),
            max_shots=int(_setting_float(settings, "sustainMaxShots",
                                         float(pol.get("max_shots", 30)))),
            max_seconds=_setting_float(settings, "sustainMaxSeconds",
                                       float(pol.get("max_seconds", 120.0))),
            psu_amps=_setting_float(settings, "sustainPsuAmps", 1.0),
            psu_volts=_setting_float(settings, "sustainPsuVolts", self._params.charge_voltage),
            charge_r_ohm=_setting_float(settings, "sustainChargeROhm", 22.0),
            recharge_frac=float(pol.get("recharge_frac", 0.96)),
            floor_frac=float(pol.get("floor_frac", 0.60)),
            recharge_timeout_s=float(pol.get("recharge_timeout_s", 30.0)),
            pass_timeout_ms=float(pol.get("pass_timeout_ms", 20000.0)),
            manual_offset_mm=(float(ret_offset) if ret_offset else None),
        )
        v_max = self._profile.circuit.get("voltage_max_V")
        if v_max and cfg.psu_volts > v_max:
            carb.log_error(f"[SUSTAIN] PSU {cfg.psu_volts}V exceeds the {v_max}V board invariant")
        carb.log_warn(
            f"[SUSTAIN] ON: {cfg.max_shots} shots max | {cfg.max_seconds:.0f} s max | "
            f"on={cfg.on_time_us:.0f} us | {cfg.cans} can(s) | PSU {cfg.psu_volts:.1f} V / "
            f"{cfg.psu_amps:.2f} A through {cfg.charge_r_ohm:.0f} ohm | refiring at "
            f"{cfg.recharge_frac * cfg.psu_volts:.2f} V, floor {cfg.floor_frac * cfg.psu_volts:.2f} V")
        carb.log_warn("[SUSTAIN] Kicks: A-forward AND B-return (mirrored). Wrong-way "
                      "passes never fire; both kicks count against the shot budget.")
        return cfg

    def _init_gate_state(self):
        """Initialize / reset all IR sensing state, for either sensing mode."""
        self._prev_z_along = None
        self._gate_times = {}
        self._gate_triggered = {}
        for name in self._params.gates:
            self._gate_times[name] = None
            self._gate_triggered[name] = False
        self._approach_velocity = None
        self._exit_velocity = None
        self._gate_exit_measured = False
        self._predicted_fire_time = None

        # Station sensing (rig profiles). Left empty for the legacy gate
        # profile so that path stays exactly as it was.
        self._stations = {}
        self._firing_ctl = None
        self._gate_window = None
        # Sustain: the leg state machine that owns the firing decision, and
        # the pulse-level bookkeeping it needs from this side.
        self._sustain = None
        self._shot_dv_mm_s = 0.0
        self._ramp_exit = None        # (t_s, v_out_mps, side) while beyond the flat edge
        self._ramp_transfers = []
        sustain_cfg = getattr(self, "_sustain_cfg", None)
        if self._profile is not None and self._profile.sensing_mode == "stations":
            for name, spec in self._profile.station_specs().items():
                self._stations[name] = VirtualStation(
                    name, spec["channel_x_mm"], spec["pitch_mm"],
                    rev=spec["order_rev"])
            self._firing_ctl = FiringController(
                self._profile.firing,
                self._stations[self._profile.sensing["station_in"]])
            on_us = sustain_cfg.on_time_us if sustain_cfg is not None else None
            self._gate_window = self._profile.gate_window_us(on_us)
            carb.log_warn(
                f"[RIG] Profile '{self._profile.name}': 2x"
                f"{self._profile.sensing['n_channels']}-channel stations, "
                f"pitch {self._profile.sensing['pitch_mm']}mm, "
                f"gate {self._gate_window['on_time_us']:.0f}us requested -> "
                f"{self._gate_window['gate_us']:.0f}us physical")
            if sustain_cfg is not None:
                sm = _import_sustain_model()
                bank = sm.BankModel(
                    sm.bank_capacitance_F(self._profile, sustain_cfg.cans),
                    sustain_cfg.charge_r_ohm, sustain_cfg.psu_volts,
                    sustain_cfg.psu_amps,
                    retention=sm.bank_retention_table(self._profile, sustain_cfg.cans))
                # V_start is the bank at the start of the run: the PSU's
                # setpoint, as the firmware reads it before the first shot.
                self._sustain = SustainLoop(
                    self._profile, self._stations, sustain_cfg, bank,
                    v_start=sustain_cfg.psu_volts, t0_us=0.0)
                carb.log_warn(
                    f"[SUSTAIN] bank C={bank.C * 1e6:.0f}uF (100 Hz), "
                    f"RC={bank.tau:.3f}s, CC knee {bank.v_knee:.1f}V; "
                    f"leg fwd armed at station {self._sustain.trigger_station()}")

    def on_shutdown(self):
        carb.log_info("[omni.marble.coaster] Shutting down")
        self._update_sub = None
        self._unsubscribe_physics()
        self._write_trajectory()  # safety flush if a run was never stopped
        if self._window:
            self._window.destroy()
            self._window = None

    def _build_ui(self):
        """Build the control panel UI."""
        self._window = ui.Window("Marble Coaster Control", width=380, height=650)

        with self._window.frame:
            with ui.VStack(spacing=8):
                ui.Label("Scene", style={"font_size": 18})
                ui.Button("Load Scene", clicked_fn=self._load_scene, height=30)
                ui.Button("Configure PhysX", clicked_fn=self._configure_physx, height=30)

                ui.Spacer(height=10)
                ui.Label("RLC Circuit", style={"font_size": 18})

                with ui.HStack(spacing=4):
                    ui.Label("Charge Voltage (V):", width=160)
                    self._voltage_field = ui.FloatField(width=100)
                    self._voltage_field.model.set_value(self._params.charge_voltage)

                with ui.HStack(spacing=4):
                    ui.Label("Capacitance (uF):", width=160)
                    self._cap_field = ui.FloatField(width=100)
                    self._cap_field.model.set_value(self._params.capacitance_uF)

                with ui.HStack(spacing=4):
                    ui.Label("Num Turns:", width=160)
                    self._turns_field = ui.IntField(width=100)
                    self._turns_field.model.set_value(self._params.num_turns)

                with ui.HStack(spacing=4):
                    ui.Label("Chi Effective:", width=160)
                    self._chi_field = ui.FloatField(width=100)
                    self._chi_field.model.set_value(self._params.chi_eff)

                ui.Button("Update Parameters", clicked_fn=self._update_params, height=30)

                ui.Spacer(height=10)
                ui.Label("Derived Values", style={"font_size": 18})
                self._derived_label = ui.Label(
                    f"Peak I: {self._params.peak_current:.0f}A | "
                    f"Regime: {self._params.regime} | "
                    f"zeta: {self._params.zeta:.3f}\n"
                    f"L: {self._params.inductance_uH:.1f}uH | "
                    f"R: {self._params.R_total:.4f}ohm | "
                    f"E: {self._params.stored_energy:.1f}J",
                    word_wrap=True,
                )

                ui.Spacer(height=10)
                ui.Label("Simulation", style={"font_size": 18})
                ui.Button("Start Simulation", clicked_fn=self._start_simulation, height=30)
                ui.Button("Stop Simulation", clicked_fn=self._stop_simulation, height=30)
                ui.Button("Reset Marble", clicked_fn=self._reset_marble, height=30)

                ui.Spacer(height=10)
                ui.Label("Status", style={"font_size": 18})
                self._status_label = ui.Label("Ready", word_wrap=True)
                self._realtime_label = ui.Label(
                    "I: -- | V_cap: -- | T_wire: -- | F: --",
                    word_wrap=True,
                )

    def _scene_path(self):
        """Which USD scene this profile runs in."""
        if self._profile is not None and self._profile.sensing_mode == "stations":
            return RIG_SCENE_PATH
        return SCENE_PATH

    def _load_scene(self):
        """Load the USD scene for the active profile."""
        path = self._scene_path()
        scene_path = str(path).replace("\\", "/")
        if not path.exists():
            self._status_label.text = f"Scene not found: {scene_path}"
            if path is RIG_SCENE_PATH:
                carb.log_error(
                    f"[RIG] {path.name} missing -- build it with "
                    f"'uv run python scripts/setup_rig_scene.py'")
            return

        omni.usd.get_context().open_stage(scene_path)
        self._status_label.text = f"Loaded: {path.name}"

        if self._profile is not None and self._profile.sensing_mode == "stations":
            # The rig track is authored in the rig's own frame: coil centre at
            # the origin, x along travel. Setting the axis to +x makes the
            # sim's z_along identically the rig's x, so the profile's published
            # channel positions need no conversion.
            self._coil_position = [0.0, RIG_BALL_CENTRE_Y, RIG_COIL_AXIS_Z]
            self._coil_axis = [1.0, 0.0, 0.0]
            carb.log_warn(
                f"[RIG] Coil at {self._coil_position} axis +x; "
                f"z_along == rig x")
            # Deliberately NOT reading the coil back from USD: that path
            # overwrites capacitance and charge voltage from the legacy
            # coil_geometry layer and would undo the measured circuit.
            return

        self._read_coil_from_usd()

    def _read_coil_from_usd(self):
        """Read coil position and properties from the loaded USD stage."""
        stage = omni.usd.get_context().get_stage()
        if not stage:
            return

        coil_prim = stage.GetPrimAtPath("/World/Coil")
        if coil_prim:
            xform = UsdGeom.Xformable(coil_prim)
            for op in xform.GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                    pos = op.Get()
                    self._coil_position = [pos[0], pos[1], pos[2]]

            for attr_name, field in [
                ("coilLauncher:innerRadius", "inner_radius"),
                ("coilLauncher:outerRadius", "outer_radius"),
                ("coilLauncher:capacitance", "capacitance_uF"),
                ("coilLauncher:chargeVoltage", "charge_voltage"),
            ]:
                attr = coil_prim.GetAttribute(attr_name)
                if attr and attr.Get() is not None:
                    setattr(self._params, field, attr.Get())

            # Recompute everything downstream of the values just overwritten.
            # This used to set R_mean by hand and stop, leaving inductance,
            # zeta, regime and peak current describing the PREVIOUS circuit --
            # invisible while the USD layer happened to agree with the config,
            # and silently wrong the moment it did not.
            self._params.recompute_derived()
            carb.log_info(f"Coil position: {self._coil_position}, "
                          f"zeta={self._params.zeta:.4f} {self._params.regime}")

    def _configure_physx(self):
        """Apply PhysxSchema settings."""
        stage = omni.usd.get_context().get_stage()
        if not stage:
            self._status_label.text = "No stage loaded"
            return

        physics_scene = stage.GetPrimAtPath("/World/PhysicsScene")
        if physics_scene:
            physx_scene = PhysxSchema.PhysxSceneAPI.Apply(physics_scene)
            physx_scene.CreateEnableCCDAttr(True)
            # PhysX runs this many 1/N-second substeps per app tick, but the
            # body pose is only observable once the whole tick's advance has
            # been fetched. So the number of substeps per tick IS the
            # observation staleness: at 500 steps/s against a ~31Hz tick the
            # pose freezes for 16 steps (~32ms) at a time. Overridable so the
            # trade-off between integration resolution and observation
            # resolution can be measured rather than assumed.
            steps = int(carb.settings.get_settings().get_as_int(
                "/exts/omni.marble.coaster/physicsStepsPerSecond") or 0) or 500
            physx_scene.CreateTimeStepsPerSecondAttr(steps)
            carb.log_warn(f"[PHYSX] timeStepsPerSecond={steps}, CCD on")
            physx_scene.CreateEnableStabilizationAttr(True)

            # CPU dynamics. GPU dynamics is ON by default in PhysX 110, and
            # under it the body pose lives in GPU buffers whose readback is
            # deliberately elided -- which is why get_rigidbody_transformation()
            # returned the same stale value as USD. This scene is one marble;
            # CPU PhysX is faster here anyway, and it restores both readback
            # and determinism.
            physx_scene.CreateEnableGPUDynamicsAttr(False)

            # With TGS an external force is otherwise integrated only on the
            # FIRST solver iteration. Ours varies sharply with position, so
            # that materially changes the result.
            try:
                physx_scene.CreateEnableExternalForcesEveryIterationAttr(True)
            except AttributeError:
                carb.log_warn("[PHYSX] enableExternalForcesEveryIteration not "
                              "available in this PhysX build")

            physx_scene.CreateEnableEnhancedDeterminismAttr(True)

            if self._physx is not None:
                try:
                    suppressed = self._physx.is_readback_suppressed()
                    carb.log_warn(f"[PHYSX] GPU readback suppressed: {suppressed}"
                                  + ("  <-- poses cannot be fresh; the pose "
                                     "reads below will be stale"
                                     if suppressed else ""))
                except Exception:                          # noqa: BLE001
                    pass

        marble_prim = stage.GetPrimAtPath("/World/Marble")
        if marble_prim:
            physx_rb = PhysxSchema.PhysxRigidBodyAPI.Apply(marble_prim)
            physx_rb.CreateEnableCCDAttr(True)
            # Damping is profile-driven on the rig: zero in the "fitted" loss
            # mode (the fitted forces carry the whole loss) and the matched
            # equivalent in "physx" mode. The legacy profile keeps the values
            # its reference trajectory was captured with.
            if self._profile is not None and self._profile.sensing_mode == "stations":
                lin, ang = self._profile.physx_damping(self._loss_mode)
            else:
                lin, ang = 0.01, 0.05
            physx_rb.CreateLinearDampingAttr(float(lin))
            physx_rb.CreateAngularDampingAttr(float(ang))
            carb.log_warn(f"[PHYSX] marble damping linear={lin:g}/s angular={ang:g}/s "
                          f"(loss mode {self._loss_mode})")

        marble_geom = stage.GetPrimAtPath("/World/Marble/Geom")
        if marble_geom:
            try:
                physx_col = PhysxSchema.PhysxCollisionAPI.Apply(marble_geom)
                physx_col.CreateContactOffsetAttr(0.5)
                physx_col.CreateRestOffsetAttr(0.1)
            except Exception as e:
                carb.log_warn(f"Could not set contact offsets: {e}")

        self._status_label.text = "PhysX configured: CCD on, 500 Hz"

    def _update_params(self):
        """Read UI fields and recompute all RLC parameters from scratch.

        CoilParams.__init__ reads from JSON config as source of truth.
        UI fields override only the 4 user-adjustable values.
        """
        self._params = CoilParams()
        # Override with UI field values (user-adjustable subset)
        self._params.charge_voltage = self._voltage_field.model.get_value_as_float()
        self._params.capacitance_uF = self._cap_field.model.get_value_as_float()
        self._params.num_turns = int(self._turns_field.model.get_value_as_int())
        self._params.chi_eff = self._chi_field.model.get_value_as_float()

        # Full recompute so overrides propagate consistently (e.g. num_turns
        # changes inductance, which changes the RLC regime and peak current)
        self._params.recompute_derived()

        self._em = PINNForceComputer(self._params, self._pinn_model, self._pinn_device)

        self._derived_label.text = (
            f"Peak I: {self._params.peak_current:.0f}A | "
            f"Regime: {self._params.regime} | "
            f"zeta: {self._params.zeta:.3f}\n"
            f"L: {self._params.inductance_uH:.1f}uH | "
            f"R: {self._params.R_total:.4f}ohm | "
            f"E: {self._params.stored_energy:.1f}J"
        )
        self._status_label.text = (
            f"Updated: V={self._params.charge_voltage}V, "
            f"C={self._params.capacitance_uF}uF, "
            f"I_peak={self._params.peak_current:.0f}A"
        )

    def _start_simulation(self):
        """Subscribe to PhysX step callback and start timeline."""
        self._triggered = False
        self._trigger_time = 0.0
        self._sim_time = 0.0
        self._pulse_cut = False
        self._pulse_cut_time = 0.0
        self._I_at_cut = 0.0
        self._log_counter = 0
        self._traj_rows = []

        # Reset circuit state
        p = self._params
        self._circuit_I = 0.0
        self._circuit_Q_cap = p.capacitance_uF * 1e-6 * p.charge_voltage
        self._wire_temp = p.ambient_temp
        self._prev_B = 0.0
        self._shot_dv_mm_s = 0.0
        self._ramp_exit = None
        self._ramp_transfers = []
        self._prev_marble_pos = None
        if self._sustain is not None:
            # The bank starts at V_start (the PSU setpoint), not the profile's
            # nominal charge voltage; every later shot fires at whatever the
            # closed-form recharge has reached.
            self._circuit_Q_cap = p.capacitance_uF * 1e-6 * self._sustain.v_start
            carb.log_warn(f"[SUSTAIN] bank {self._sustain.v_start:.2f} V at start")

        # Cache PhysX integer IDs for apply_force_at_pos
        stage = omni.usd.get_context().get_stage()
        self._physx_sim = get_physx_simulation_interface()
        self._stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
        self._marble_prim_id = PhysicsSchemaTools.sdfPathToInt("/World/Marble")

        self._params.log_specs()

        if self._manual_stepping:
            self._begin_manual_stepping()
            return

        self._subscribe_physics()
        timeline = omni.timeline.get_timeline_interface()
        timeline.play()
        self._status_label.text = "Simulation running (PhysX-native + PINN)..."

    # -- manual stepping ---------------------------------------------------
    #
    # The timeline drives PhysX by handing it a whole frame of elapsed time,
    # which it divides into 1/timeStepsPerSecond substeps -- but it only makes
    # the body pose observable once the entire batch has been fetched. At 500
    # steps/s against a ~31Hz tick that is 16 steps, so the pose is frozen for
    # ~32ms at a time. The rig's pulse is 191us: 168x SHORTER than that, so the
    # whole shot would be computed at one stale position.
    #
    # Manual stepping removes the batching entirely. simulate_scene() is
    # documented to "simulate the exact elapsedTime passed. No substepping will
    # happen", so one simulate/fetch pair per step gives per-step truth by
    # construction -- and makes the run deterministic, since it no longer
    # depends on how much wall time a frame took.
    #
    # This is necessarily offline: resolving a 191us pulse needs 25-50kHz, and
    # PhysX at 10kHz already runs at ~0.05x real time. That is fine -- we are
    # computing a trajectory, not driving hardware.

    def _begin_manual_stepping(self):
        """Unhook PhysX from the app tick and drive it ourselves."""
        stage = omni.usd.get_context().get_stage()
        self._manual_time = 0.0
        self._scene_path_id = PhysicsSchemaTools.sdfPathToInt("/World/PhysicsScene")

        try:
            # Aliased import: a bare `import omni.physxstageupdate` would bind
            # the name `omni` locally and shadow the module-level one for the
            # whole function.
            import omni.physxstageupdate as physxstageupdate
            self._stage_update_node = \
                physxstageupdate.get_physx_stage_update_node_interface()
            if self._stage_update_node.is_node_attached():
                self._stage_update_node.detach_node()
        except Exception as ex:                            # noqa: BLE001
            carb.log_error(f"[MANUAL] could not detach the stage-update node "
                           f"({ex}); the timeline would fight our stepping")
            self._manual_stepping = False
            self._subscribe_physics()
            omni.timeline.get_timeline_interface().play()
            return

        self._physx.start_simulation()
        self._physx_sim.attach_stage(self._stage_id)
        self._manual_active = True

        carb.log_warn(
            f"[MANUAL] driving PhysX directly at dt={self._manual_dt*1e6:.0f}us "
            f"({1.0/self._manual_dt:.0f} Hz), stage-update node detached. "
            f"The 191us pulse now gets "
            f"{191e-6/self._manual_dt:.0f} samples."
            + (f" Adaptive: {self._manual_coarse_dt*1e6:.0f}us while the coil is "
               f"idle, fine from {self._manual_fine_lead_s*1e3:.1f}ms before a "
               f"fire until the current is gone."
               if self._manual_coarse_dt > self._manual_dt else " Fixed step."))
        self._status_label.text = "Simulation running (manual PhysX stepping)..."

    def _frame_viewport_on_track(self):
        """Point the active viewport camera at the track (mm-scale scene)."""
        try:
            from omni.kit.viewport.utility import (frame_viewport_prims,
                                                   get_active_viewport)
            vp = get_active_viewport()
            if vp is not None:
                frame_viewport_prims(vp, prims=["/World/Track"])
        except Exception as ex:                            # noqa: BLE001
            carb.log_warn(f"[VIEW] could not frame the track: {ex}")

    def _next_manual_dt(self):
        """The step to take next: fine while the coil can act, coarse otherwise.

        Fine whenever a pulse or its freewheel tail is live, and from
        FINE_LEAD before a planned fire. A coarse step is clipped so it ends
        exactly where that fine window starts, so the fire decision is taken
        on the same 20 us grid as fixed stepping. With no planned-fire clock
        to look at (the legacy gate path) it stays fine throughout.
        """
        t_fire_us = None
        has_clock = True
        if self._sustain is not None:
            loop = self._sustain
            if loop.state == loop.ARMED:
                t_fire_us = loop.t_fire_planned_us
        elif self._firing_ctl is not None:
            ctl = self._firing_ctl
            if ctl.state == FiringController.ARMED:
                t_fire_us = ctl.fire_at_us
        else:
            has_clock = False
        in_zone = False
        z = self._prev_z_along
        if z is not None and self._profile is not None:
            face = 0.5 * float(self._profile.coil.get("former_length_mm", 45.56))
            in_zone = abs(abs(z) - face) < self._manual_fine_band_mm
        if self._sim_time < self._manual_fine_until:
            in_zone = True
        return choose_manual_dt(
            self._manual_dt, self._manual_coarse_dt, self._triggered,
            None if t_fire_us is None else t_fire_us * 1e-6,
            self._sim_time, self._manual_fine_lead_s, has_clock, in_zone)

    def _manual_step_batch(self, count, budget_s=None):
        """Advance up to `count` steps, one simulate/fetch pair each, stopping
        early once `budget_s` of wall time has passed so the UI keeps drawing."""
        if not self._manual_active:
            return
        t_end = None if budget_s is None else time.perf_counter() + budget_s
        for _ in range(count):
            if t_end is not None and time.perf_counter() >= t_end:
                break
            dt = self._next_manual_dt()
            if dt > self._manual_dt:
                self._manual_n_coarse += 1
            else:
                self._manual_n_fine += 1
            self._physx_sim.simulate_scene(self._scene_path_id, dt,
                                           self._manual_time)
            self._physx_sim.fetch_results_scene(self._scene_path_id)
            self._manual_time += dt
            self._on_physics_step(dt)
        # The stage-update node is detached, so nothing else writes the pose
        # back to USD: publish it once per frame so the viewport shows the
        # ball moving. Output only -- the step loop reads PhysX, not USD.
        try:
            self._physx.update_transformations(False, True, False)
        except Exception as ex:                            # noqa: BLE001
            if not getattr(self, "_pose_publish_warned", False):
                self._pose_publish_warned = True
                carb.log_warn(f"[MANUAL] pose publish failed ({ex}); the "
                              f"viewport will only update at the end")

    def _end_manual_stepping(self):
        """Hand PhysX back to the timeline."""
        if not self._manual_active:
            return
        self._manual_active = False
        carb.log_warn(f"[MANUAL] steps: {self._manual_n_fine} fine, "
                      f"{self._manual_n_coarse} coarse, "
                      f"sim time {self._sim_time:.3f}s")
        try:
            # Publish the final pose so the viewport is not left behind.
            self._physx.update_transformations(True, True, False)
            self._physx_sim.detach_stage()
        except Exception as ex:                            # noqa: BLE001
            carb.log_warn(f"[MANUAL] detach failed: {ex}")
        try:
            if self._stage_update_node is not None:
                self._stage_update_node.attach_node()
        except Exception as ex:                            # noqa: BLE001
            carb.log_warn(f"[MANUAL] could not reattach the stage node: {ex}")

    def _stop_simulation(self):
        """Stop simulation and write the trajectory CSV."""
        self._end_manual_stepping()
        timeline = omni.timeline.get_timeline_interface()
        timeline.stop()
        self._unsubscribe_physics()
        traj_path = self._write_trajectory()
        if traj_path is not None:
            self._status_label.text = f"Simulation stopped — trajectory: {traj_path.name}"
        else:
            self._status_label.text = "Simulation stopped"
        self._write_sustain_records()

    def _write_sustain_records(self):
        """Per-shot records to results/trajectories/kit_sustain_<stamp>.csv and
        the run summary, in the firmware's format, to the console."""
        loop = self._sustain
        if loop is None or (not loop.records and loop.n_shots == 0):
            return None
        if not loop.finished:
            loop.finish(self._sim_time * 1e6, "stopped")
        cfg = loop.settings
        TRAJECTORY_DIR.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        path = TRAJECTORY_DIR / f"kit_sustain_{stamp}.csv"
        lc = loop.limit_cycle()
        far, entry = loop.excursion_losses()
        meta = {
            "source": "omni.marble.coaster Kit extension sustain (PhysX + PINN)",
            "profile": self._profile.name,
            "cans": cfg.cans,
            "on_time_us": cfg.on_time_us,
            "gate_us": self._gate_window["gate_us"],
            "psu_volts": cfg.psu_volts,
            "psu_amps": cfg.psu_amps,
            "charge_r_ohm": cfg.charge_r_ohm,
            "v_start": loop.v_start,
            "recharge_frac": cfg.recharge_frac,
            "floor_frac": cfg.floor_frac,
            "fire_offset_mm": self._profile.firing.get("fire_offset_mm", 0.0),
            "ret_manual_offset_mm": (cfg.manual_offset_mm if cfg.manual_offset_mm is not None
                                     else self._profile.firing_return.get("manual_offset_mm", 0.0)),
            "loss_mode": self._loss_mode,
            "ramp_mode": self._ramp_mode,
            "losses_sha256": self._profile.track_losses.get("source", {}).get("sha256", ""),
            "pinn_checkpoint": PINN_CHECKPOINT.name,
            "reason": loop.reason,
            "n_shots": loop.n_shots,
            "t_end_s": round((loop.t_end_us or 0.0) * 1e-6, 3),
            "limit_cycle_v_in": round(lc["v_in"], 4) if lc["v_in"] else "",
            "limit_cycle_trend": lc["trend"],
            "far_ramp_loss_mps": "/".join("%.3f" % d for d in far),
            "entry_ramp_loss_mps": "/".join("%.3f" % d for d in entry),
            "ramp_transfers": len(self._ramp_transfers),
        }
        write_records_csv(path, loop.records, meta)
        carb.log_warn("  " + "=" * 58)
        carb.log_warn(f"  SUSTAIN (Kit) -- {cfg.cans} can(s) | on={cfg.on_time_us:.0f} us | "
                      f"losses {self._loss_mode}/{self._ramp_mode}")
        for t_s, text in loop.events:
            carb.log_warn(f"  [{t_s:6.2f}s] {text}")
        for line in loop.summary_lines():
            carb.log_warn(line)
        carb.log_warn(f"[SUSTAIN] Wrote {len(loop.records)} kick records to {path}")
        return path

    def _write_trajectory(self):
        """Write recorded per-step rows to results/trajectories/kit_launch_*.csv.

        Metadata (run parameters, checkpoint, gate times, boost) goes into
        '# key=value' header lines before the CSV column row. Returns the
        written path, or None if there was nothing to write.
        """
        rows = getattr(self, "_traj_rows", None)
        if not rows:
            return None

        p = self._params
        TRAJECTORY_DIR.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        path = TRAJECTORY_DIR / (
            f"kit_launch_{p.charge_voltage:.0f}V_{p.capacitance_uF:.0f}uF_{stamp}.csv"
        )

        meta = {
            "source": "omni.marble.coaster Kit extension (PhysX + PINN)",
            "charge_voltage_V": p.charge_voltage,
            "capacitance_uF": p.capacitance_uF,
            "num_turns": p.num_turns,
            "chi_eff": p.chi_eff,
            "inductance_uH": round(p.inductance_uH, 4),
            "R_total_ohm": round(p.R_total, 5),
            "stored_energy_J": round(p.stored_energy, 4),
            "rlc_regime": p.regime,
            "pinn_checkpoint": PINN_CHECKPOINT.name,
            "pinn_step": self._pinn_metadata.get("step", "?"),
            "pinn_derived_b": self._pinn_metadata.get("derived_b", "?"),
            "approach_velocity_mm_s": (
                round(self._approach_velocity, 2) if self._approach_velocity else ""
            ),
            "exit_velocity_mm_s": (
                round(self._exit_velocity, 2) if self._exit_velocity else ""
            ),
            "boost_ratio": (
                round(self._exit_velocity / self._approach_velocity, 3)
                if self._exit_velocity and self._approach_velocity else ""
            ),
        }
        for gate_name, gate_time in self._gate_times.items():
            meta[f"gate_{gate_name}_t_s"] = (
                round(gate_time, 6) if gate_time is not None else ""
            )

        with open(path, "w", newline="", encoding="utf-8") as f:
            for key, value in meta.items():
                f.write(f"# {key}={value}\n")
            writer = csv.writer(f)
            writer.writerow(TRAJ_COLUMNS)
            writer.writerows(rows)

        self._traj_rows = []
        carb.log_warn(f"[TRAJ] Wrote {len(rows)} steps to {path}")
        return path

    def _reset_marble(self):
        """Reset marble to initial position."""
        stage = omni.usd.get_context().get_stage()
        if not stage:
            return

        marble_prim = stage.GetPrimAtPath("/World/Marble")
        if marble_prim:
            xform = UsdGeom.Xformable(marble_prim)
            for op in xform.GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                    op.Set(op.Get(0))
                    break

        self._triggered = False
        self._trigger_time = 0.0
        self._sim_time = 0.0
        self._pulse_cut = False
        self._pulse_cut_time = 0.0
        self._I_at_cut = 0.0
        self._circuit_I = 0.0
        p = self._params
        self._circuit_Q_cap = p.capacitance_uF * 1e-6 * p.charge_voltage
        self._circuit_I_rms = 0.0
        self._circuit_I_peak = 0.0
        self._wire_temp = p.ambient_temp
        self._prev_B = 0.0
        self._log_counter = 0
        self._init_gate_state()
        self._status_label.text = "Marble reset"
        self._realtime_label.text = "I: -- | V_cap: -- | T_wire: -- | F: --"

    def _subscribe_physics(self):
        if self._physx_sub is not None:
            return
        physx = omni.physx.get_physx_interface()
        # Subscribe POST-step where available. subscribe_physics_step_events
        # gives no ordering guarantee at all -- neither that the previous step's
        # results have been fetched nor that our force lands before the solver
        # runs. The pre/post variant at least makes the phase explicit.
        try:
            self._physx_sub = physx.subscribe_physics_on_step_events(
                self._on_physics_step, False, 0)      # pre_step=False -> post
        except AttributeError:
            carb.log_warn("[PHYSX] ordered step events unavailable; falling "
                          "back to the unordered subscription")
            self._physx_sub = physx.subscribe_physics_step_events(
                self._on_physics_step)

    def _unsubscribe_physics(self):
        self._physx_sub = None

    def _rlc_current(self, t_since_trigger):
        """Compute RLC discharge current (delegates to CoilPhysics)."""
        return self._params.rlc_current(t_since_trigger)

    def _coupled_rlc_step(self, dt, z_along, vel_axial):
        """Step the coupled electromechanical RLC ODE with sub-stepping."""
        max_substep = 1e-5
        n_substeps = max(1, int(math.ceil(dt / max_substep)))
        sub_dt = dt / n_substeps

        I_sq_sum = 0.0
        I_peak = 0.0
        for _ in range(n_substeps):
            self._coupled_rlc_single_step(sub_dt, z_along, vel_axial)
            I_sq_sum += self._circuit_I ** 2
            I_peak = max(I_peak, abs(self._circuit_I))

        self._circuit_I_rms = math.sqrt(I_sq_sum / n_substeps)
        self._circuit_I_peak = I_peak

    def _coupled_rlc_single_step(self, dt, z_along, vel_axial):
        """Single RK4 step of the coupled RLC ODE."""
        p = self._params
        R = p.R_total
        C = p.capacitance_uF * 1e-6
        L = p.inductance_H

        # The marble as an inductance perturbation, from the same on-axis
        # field and susceptibility the force model uses (TWIN_AUDIT S-6). The
        # trapezoid-overlap-times-0.01 model that lived here disagreed with the
        # force half by 8-17x; harmless for dv, wrong for the early slope.
        L_eff = L + p.marble_inductance_H(z_along)
        dLdx = p.marble_dL_dx_H_per_mm(z_along)

        I = self._circuit_I
        Q_cap = self._circuit_Q_cap

        def derivs(I_v, Q_v):
            V_cap = Q_v / C
            # [H/mm]*[mm/s] is already V/A; an extra 1e-3 here made the
            # coupling 1000x too small. See rlc_circuit.coupled_rlc_step.
            back_emf = dLdx * vel_axial * I_v
            dI = (V_cap - R * I_v - back_emf) / L_eff
            dQ = -I_v
            return dI, dQ

        k1_I, k1_Q = derivs(I, Q_cap)
        k2_I, k2_Q = derivs(I + 0.5 * dt * k1_I, Q_cap + 0.5 * dt * k1_Q)
        k3_I, k3_Q = derivs(I + 0.5 * dt * k2_I, Q_cap + 0.5 * dt * k2_Q)
        k4_I, k4_Q = derivs(I + dt * k3_I, Q_cap + dt * k3_Q)

        self._circuit_I = I + (dt / 6) * (k1_I + 2 * k2_I + 2 * k3_I + k4_I)
        self._circuit_Q_cap = Q_cap + (dt / 6) * (k1_Q + 2 * k2_Q + 2 * k3_Q + k4_Q)

        if p.has_flyback_diode and self._circuit_I < 0:
            self._circuit_I = 0.0

    def _sustain_poll(self, z_along, vel_axial_now):
        """Advance the leg state machine one step and act on its event."""
        loop = self._sustain
        if loop.finished:
            return
        ev = loop.poll(self._sim_time * 1e6)
        if ev is None:
            return
        kind = ev["event"]
        t = self._sim_time
        if kind == "fire":
            p = self._params
            rec = ev["record"]
            self._triggered = True
            self._trigger_time = t
            self._approach_velocity = (rec["v_in_fit"] or 0.0) * 1000.0
            self._exit_velocity = None
            self._pulse_cut = False
            self._I_at_cut = 0.0
            self._circuit_I = 0.0
            self._prev_B = 0.0
            self._shot_dv_mm_s = 0.0
            # The bank is wherever the recharge model says it is at the pulse.
            self._circuit_Q_cap = p.capacitance_uF * 1e-6 * ev["v_bank"]
            loop.note_delivery(z_along, vel_axial_now / 1000.0)
            tag = "A>" if ev["leg"] == "fwd" else "<B"
            carb.log_warn(
                f"[EM] COIL FIRED [{tag} kick {loop.n_shots}/{loop.settings.max_shots}] "
                f"at z_along={z_along:+.2f}mm (target {rec['x_target']:+.2f}) t={t:.4f}s, "
                f"v_in={rec['v_in_fit']:.3f} m/s local "
                f"{rec['v_local'] if rec['v_local'] is None else round(rec['v_local'], 3)}"
                f"{' trim %+.1f mm' % rec['trim_mm'] if ev['leg'] == 'ret' else ''}, "
                f"bank {ev['v_bank']:.1f} V, true v {vel_axial_now / 1000.0:.3f} m/s")
        elif kind == "armed":
            rec = ev["record"]
            carb.log_warn(
                f"[SUSTAIN] {loop.leg} pass captured at {loop.trigger_station()}: "
                f"v_in {rec['v_in_fit']:.3f} m/s, firing at t={ev['t_fire_us'] * 1e-6:.4f}s "
                f"(bank {rec['v_bank_at_release']:.1f} V at release)")
        elif kind in ("skip", "rearm"):
            reason = ev.get("reason") or ev.get("record", {}).get("skip_reason")
            carb.log_warn(f"[SUSTAIN] {loop.leg} pass {kind} at t={t:.3f}s: {reason}")
        elif kind == "leg":
            rec = ev["record"]
            v_out = rec["v_out_fit"]
            carb.log_warn(
                f"[IR] {rec['leg']} kick {rec['kick_idx']}: v_out "
                f"{'--' if v_out is None else '%.3f' % v_out} m/s "
                f"(raw dv {'--' if rec['dv_raw'] is None else '%+.3f' % rec['dv_raw']}); "
                f"leg {ev['leg']} armed at station {loop.trigger_station()}")
        elif kind == "done":
            carb.log_warn(f"[SUSTAIN] run over at t={t:.2f}s: {ev['reason']}")

    def _apply_track_losses(self, dt, z_along, vel_axial, prev_z, marble_pos,
                            coil_axis_n):
        """The fitted track losses as PhysX forces (loss mode "fitted") and the
        fitted ramp transfer at the flat edge (ramp mode "fitted").

        Forces are applied at the ball's centre. A ball rolling without slip
        accelerates at (5/7) F/m under a centre force, so the fitted linear-
        speed deceleration needs rolling_inertia_factor (7/5) times m a --
        the same factor for the one-step impulse that sets the re-entry speed.
        """
        sm = sustain_model
        p = self._params
        losses = self._losses
        edge = abs(float(self._profile.track.get("flat_zone_x_mm", [-sm.FLAT_ZONE_X_MM])[0]))
        v_mps = vel_axial / 1000.0
        F_mN = 0.0

        if self._loss_mode == "fitted" and abs(z_along) <= edge and abs(v_mps) > 1e-4:
            direction = 1 if v_mps > 0 else -1
            d = sm.decel_mps2(losses, z_along, abs(v_mps), direction)
            # One step may not reverse the ball.
            d = min(d, abs(v_mps) / dt)
            F_mN = -direction * self._rolling_factor * p.marble_mass_kg * d * 1000.0

        if self._ramp_mode == "fitted" and prev_z is not None:
            out_now = abs(z_along) > edge
            out_prev = abs(prev_z) > edge
            if out_now and not out_prev:
                side = "far" if z_along > 0 else "entry"
                self._ramp_exit = (self._sim_time, abs(v_mps), side)
                carb.log_warn(f"[LOSS] left the flat onto the {side} ramp at "
                              f"{abs(v_mps):.3f} m/s (t={self._sim_time:.3f}s)")
            elif out_prev and not out_now and self._ramp_exit is not None:
                t_out, v_out, side = self._ramp_exit
                self._ramp_exit = None
                v_back = sm.excursion_return(losses, side, v_out)
                v_now = abs(v_mps)
                inward = -1 if side == "far" else +1
                if v_back is None:
                    carb.log_warn(f"[LOSS] {side} ramp: the fitted transfer parks a ball "
                                  f"leaving at {v_out:.3f} m/s; PhysX returned it at "
                                  f"{v_now:.3f} -- left as PhysX has it")
                else:
                    dv = v_back - v_now
                    F_mN += inward * self._rolling_factor * p.marble_mass_kg * dv / dt * 1000.0
                    self._ramp_transfers.append({
                        "t_out_s": t_out, "t_back_s": self._sim_time, "side": side,
                        "v_out_mps": v_out, "v_physx_back_mps": v_now, "v_back_mps": v_back})
                    carb.log_warn(
                        f"[LOSS] {side} ramp excursion {self._sim_time - t_out:.3f}s: "
                        f"out {v_out:.3f} m/s, PhysX back {v_now:.3f}, fitted "
                        f"{v_back:.3f} -> impulse {dv:+.3f} m/s applied at the edge")

        if F_mN != 0.0:
            force_vec = carb._carb.Float3(*(float(F_mN * coil_axis_n[i]) for i in range(3)))
            pos_vec = carb._carb.Float3(marble_pos[0], marble_pos[1], marble_pos[2])
            self._physx_sim.apply_force_at_pos(self._stage_id, self._marble_prim_id,
                                               force_vec, pos_vec)

    def _on_physics_step(self, dt):
        """Called each PhysX timestep — compute and apply EM force via PhysX API."""
        self._sim_time += dt
        self._log_counter = getattr(self, '_log_counter', 0) + 1

        stage = omni.usd.get_context().get_stage()
        if not stage:
            return

        marble_prim = stage.GetPrimAtPath("/World/Marble")
        if not marble_prim:
            return

        # --- Read marble state, from PhysX rather than from USD -------------
        #
        # PhysX steps on its own thread and writes transforms back to the USD
        # stage cache when it finishes, decoupled from the render tick. Reading
        # USD therefore gives a pose that is frozen for ~16 physics steps
        # (~32ms) and then jumps ~20mm at once. That is fatal here: the rig's
        # pulse is 191us, 168x SHORTER than that interval, so the whole shot
        # would be computed at one stale position.
        #
        # Enabling Time Steps Interpolation does NOT fix this -- it smooths the
        # decoupled poses for the VIEWPORT by synthesising intermediates, which
        # is exactly what a measurement must not consume. Query the engine.
        marble_pos = None
        if self._physx is not None and self._use_physx_pose:
            try:
                xf = self._physx.get_rigidbody_transformation("/World/Marble")
                if xf and xf.get("ret_val"):
                    p3 = xf["position"]
                    marble_pos = [p3[0], p3[1], p3[2]]
            except Exception as ex:                       # noqa: BLE001
                if not getattr(self, "_physx_pose_warned", False):
                    self._physx_pose_warned = True
                    carb.log_warn(f"[PHYSX] pose query unavailable ({ex}); "
                                  f"falling back to the USD transform, which "
                                  f"lags the physics step")
                self._use_physx_pose = False

        if marble_pos is None:
            xform = UsdGeom.Xformable(marble_prim)
            world_transform = xform.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            pos = world_transform.ExtractTranslation()
            marble_pos = [pos[0], pos[1], pos[2]]

        # Velocity from USD is decoupled the same way, so differentiate the
        # per-step poses instead. With a true per-step position this is the
        # more trustworthy of the two.
        cur_vel = None
        if self._use_physx_pose and self._prev_marble_pos is not None and dt > 0:
            cur_vel = [(marble_pos[i] - self._prev_marble_pos[i]) / dt
                       for i in range(3)]
        if cur_vel is None:
            rb_api = UsdPhysics.RigidBodyAPI(marble_prim)
            vel_attr = rb_api.GetVelocityAttr()
            cur_vel = vel_attr.Get() if vel_attr else None
        self._prev_marble_pos = list(marble_pos)

        # Coil-local coordinates
        p = self._params
        coil_pos = self._coil_position
        coil_axis = self._coil_axis
        ax_len = math.sqrt(sum(a * a for a in coil_axis))
        coil_axis_n = [a / ax_len for a in coil_axis]

        relative = [marble_pos[i] - coil_pos[i] for i in range(3)]
        z_along = sum(relative[i] * coil_axis_n[i] for i in range(3))
        radial_vec = [relative[i] - z_along * coil_axis_n[i] for i in range(3)]
        r = math.sqrt(sum(v * v for v in radial_vec))

        # Axial speed now, for locating channel crossings in time.
        vel_axial_now = 0.0
        if cur_vel is not None:
            vel_axial_now = sum(cur_vel[i] * coil_axis_n[i] for i in range(3))

        # --- Multi-Gate IR Sensor System ---
        prev_z = self._prev_z_along
        self._prev_z_along = z_along

        if self._firing_ctl is not None:
            # Station sensing.
            if prev_z is not None:
                half = 0.0
                if self._profile is not None:
                    half = float(
                        self._profile.sensing.get("detect_halfwidth_mm", 0.0))
                for station in self._stations.values():
                    for idx, ch_x in enumerate(station.channel_x_mm):
                        if station._got[idx]:
                            continue
                        # The hardware channel fires on the ball's LEADING
                        # EDGE -- centre still a half-width upstream. Tripping
                        # at ch_x modelled a point marble and, because the
                        # FiringController adds the half-width back into its
                        # reach, delivered every Kit shot 5.2 mm PAST the
                        # intended position. simulate_rig_shot had this fix;
                        # the extension did not.
                        # The leading edge is on the side the ball comes
                        # FROM: ch_x - half travelling +x, ch_x + half
                        # travelling -x (the return pass through B).
                        trip_x = ch_x - half if vel_axial_now >= 0 else ch_x + half
                        if gate_crossed(prev_z, z_along, trip_x):
                            # Infer the crossing from SPEED, not from the step.
                            # The marble transform comes from USD and USD only
                            # syncs at the render tick, so z_along sits frozen
                            # for ~16 physics steps and then jumps ~20mm --
                            # comparable to a whole 22.14mm channel pitch.
                            # Velocity stays current, so it locates the
                            # crossing far better than subdividing a step the
                            # motion did not actually happen in.
                            #
                            # Stamp the crossing at the TRIP position. Until
                            # 2026-09-25 this used ch_x -- the moment the
                            # centre reached the sensor, a half-width after
                            # the leading edge tripped it -- and since the
                            # controller adds the half-width to its reach,
                            # every Kit kick landed ~5 mm past target on
                            # both legs (the first live sustain run: -9.2 mm
                            # for a -13.78 target, +8.4 for +13.3).
                            t_cross = crossing_from_velocity_us(
                                z_along, trip_x, vel_axial_now,
                                self._sim_time * 1e6)
                            if t_cross is None:
                                t_cross = interpolate_crossing_us(
                                    prev_z, z_along, trip_x,
                                    self._sim_time * 1e6, dt * 1e6)
                            if t_cross is not None:
                                station.record(idx, t_cross)
        elif prev_z is not None:
            for gate_name, gate_pos in p.gates.items():
                if self._gate_triggered.get(gate_name):
                    continue
                if gate_crossed(prev_z, z_along, gate_pos):
                    self._gate_triggered[gate_name] = True
                    self._gate_times[gate_name] = self._sim_time
                    carb.log_warn(f"[IR] Gate '{gate_name}' crossed at z_along={z_along:.1f}mm "
                                  f"t={self._sim_time:.4f}s")

        # Sustain: a shot is over once the freewheel current has reached zero
        # (the diode drop brings it there in finite time). Hand the bank's
        # post-shot voltage to the loop, which recharges it in closed form,
        # and clear the pulse state so the next leg can fire.
        if (self._sustain is not None and self._triggered and self._pulse_cut):
            p_ = self._params
            tail_s = 10.0 * p_.inductance_H / max(getattr(p_, "R_freewheel", p_.R_total), 1e-6)
            if (self._circuit_I <= 0.0
                    or (self._sim_time - self._pulse_cut_time) > tail_s):
                v_post = self._circuit_Q_cap / (p_.capacitance_uF * 1e-6)
                self._sustain.note_impulse(self._shot_dv_mm_s / 1000.0)
                self._sustain.shot_done(self._sim_time * 1e6, v_post)
                carb.log_warn(
                    f"[SUSTAIN] shot {self._sustain.n_shots} done at t={self._sim_time:.4f}s: "
                    f"bank {v_post:.1f} V, coil dv {self._shot_dv_mm_s:.0f} mm/s; "
                    f"reading v_out at station {self._sustain.out_station()}")
                self._triggered = False
                self._pulse_cut = False
                self._pulse_cut_time = 0.0
                # keep the fine step through the post-kick slide
                self._manual_fine_until = (self._sim_time
                                           + getattr(self, "_manual_settle_s", 0.0))
                self._I_at_cut = 0.0
                self._circuit_I = 0.0
                self._prev_B = 0.0
                self._shot_dv_mm_s = 0.0

        # Station firing: fit v_in from the full pass, then time the pulse to
        # land at the coil's entry face. In sustain the leg state machine
        # owns the decision (fwd at A, ret at B, bank release, budget).
        if self._sustain is not None:
            self._sustain_poll(z_along, vel_axial_now)
        elif self._firing_ctl is not None and not self._triggered:
            state = self._firing_ctl.update(self._sim_time * 1e6)
            if state == FiringController.FIRED:
                self._triggered = True
                self._trigger_time = self._sim_time
                self._approach_velocity = self._firing_ctl.v_in_mps * 1000.0
                carb.log_warn(
                    f"[EM] COIL FIRED at z_along={z_along:.1f}mm "
                    f"t={self._sim_time:.4f}s, v_in={self._approach_velocity:.0f}mm/s "
                    f"(slack {self._firing_ctl.slack_us:.0f}us)")
                if self._firing_ctl.fit_suspect:
                    carb.log_warn(
                        f"[IR] WARNING: station fit residual "
                        f"{self._firing_ctl.residual_us:.0f}us -- the fit is not "
                        f"describing the motion, so v_in and the fire timing "
                        f"are suspect")
            elif state == FiringController.ABORTED:
                if not getattr(self, "_abort_logged", False):
                    self._abort_logged = True
                    carb.log_warn(f"[EM] SHOT ABORTED: {self._firing_ctl.abort_reason}")

        # Station exit velocity: station B's own fit, so v_out inherits exactly
        # the same estimator and biases as v_in.
        #
        # Only after a shot actually FIRED. An aborted shot has no trustworthy
        # v_in, so there is no dv to quote -- the rig discards such shots
        # entirely rather than logging a record. Reporting v_out alone here
        # would put a number next to the word "boost" that means nothing.
        if (self._firing_ctl is not None and self._sustain is None and self._triggered
                and self._approach_velocity and self._exit_velocity is None):
            st_out = self._stations[self._profile.sensing["station_out"]]
            if st_out.complete():
                v_out = st_out.velocity_mps()
                if v_out:
                    self._exit_velocity = v_out * 1000.0
                    dv = self._exit_velocity - self._approach_velocity
                    carb.log_warn(
                        f"[IR] EXIT VELOCITY: {self._exit_velocity:.1f} mm/s "
                        f"= {v_out:.3f} m/s (dv={dv/1000:.4f} m/s, "
                        f"boost {self._exit_velocity/self._approach_velocity:.2f}x)")

        # Compute approach velocity from vel_in pair
        t1 = self._gate_times.get("vel_in_1")
        t2 = self._gate_times.get("vel_in_2")
        if (self._firing_ctl is None and t1 is not None and t2 is not None
                and self._approach_velocity is None):
            dt_gates = t2 - t1
            if abs(dt_gates) > 1e-6:
                dist = p.gates["vel_in_2"] - p.gates["vel_in_1"]
                self._approach_velocity = dist / dt_gates
                carb.log_warn(f"[IR] Approach velocity: {self._approach_velocity:.1f} mm/s "
                              f"(dt={dt_gates*1000:.2f}ms over {dist:.0f}mm)")

                dist_to_entry = p.gates["entry"] - p.gates["vel_in_2"]
                eta = dist_to_entry / self._approach_velocity if self._approach_velocity > 0 else 0
                self._predicted_fire_time = self._sim_time + eta
                carb.log_warn(f"[IR] Predicted entry in {eta*1000:.1f}ms "
                              f"(fire at t={self._predicted_fire_time:.4f}s)")

        # Entry gate: trigger the coil
        if (self._firing_ctl is None and not self._triggered
                and self._gate_triggered.get("entry")):
            self._triggered = True
            self._trigger_time = self._sim_time
            vel_str = f", v_approach={self._approach_velocity:.0f}mm/s" if self._approach_velocity else ""
            carb.log_warn(f"[EM] COIL FIRED at z_along={z_along:.1f}mm "
                          f"t={self._sim_time:.4f}s{vel_str}")

        # Kinematics shared by coasting and firing steps
        vel_axial = 0.0
        if cur_vel is not None:
            vel_axial = sum(cur_vel[i] * coil_axis_n[i] for i in range(3))

        # Track losses on the rig: the fitted laws as explicit forces, and the
        # fitted ramp transfer at the flat edge when so configured.
        if self._losses is not None and self._physx_sim is not None:
            self._apply_track_losses(dt, z_along, vel_axial, prev_z, marble_pos,
                                     coil_axis_n)

        # Defaults recorded on coasting steps (coil idle)
        current = 0.0
        F_r = 0.0
        F_z_mN = 0.0
        Bz = 0.0
        V_cap = self._circuit_Q_cap / (p.capacitance_uF * 1e-6)

        if self._triggered:
            # Cutoff gate: kill the pulse
            if p.switch_type == "MOSFET" and not self._pulse_cut:
                if self._firing_ctl is not None:
                    # Fixed on-time: the switch is held for the PHYSICAL gate
                    # window, which is the logged request minus the measured
                    # ~9us overhead. Conflating the two is a silent 4.5% error
                    # at the rig's 200us operating point.
                    elapsed_us = (self._sim_time - self._trigger_time) * 1e6
                    cut_now = elapsed_us >= self._gate_window["gate_us"]
                else:
                    cut_now = bool(self._gate_triggered.get("cutoff"))
                if cut_now:
                    self._pulse_cut = True
                    self._pulse_cut_time = self._sim_time
                    # Seed the freewheel decay from the LIVE coupled-ODE state.
                    # See the decay branch below for why this is captured here.
                    self._I_at_cut = abs(self._circuit_I)
                    detail = (f"after {self._gate_window['gate_us']:.0f}us, "
                              f"I={self._I_at_cut:.0f}A"
                              if self._firing_ctl is not None else "")
                    carb.log_warn(f"[EM] PULSE CUT at z_along={z_along:.1f}mm "
                                  f"t={self._sim_time:.4f}s {detail}")

            # Compute gate-measured exit velocity from vel_out pair
            t_o1 = self._gate_times.get("vel_out_1")
            t_o2 = self._gate_times.get("vel_out_2")
            if (self._firing_ctl is None and t_o1 is not None and t_o2 is not None
                    and not getattr(self, '_gate_exit_measured', False)):
                dt_out = t_o2 - t_o1
                if abs(dt_out) > 1e-6:
                    self._gate_exit_measured = True
                    dist_out = p.gates["vel_out_2"] - p.gates["vel_out_1"]
                    gate_exit_vel = dist_out / dt_out
                    carb.log_warn(f"[IR] EXIT VELOCITY (gate-measured): {gate_exit_vel:.1f} mm/s "
                                  f"= {gate_exit_vel/1000:.2f} m/s "
                                  f"(dt={dt_out*1000:.2f}ms over {dist_out:.0f}mm)")
                    if self._approach_velocity and self._approach_velocity > 0:
                        boost = gate_exit_vel / self._approach_velocity
                        carb.log_warn(f"[IR] Speed boost: {boost:.1f}x "
                                      f"({self._approach_velocity:.0f} -> {gate_exit_vel:.0f} mm/s)")
                    self._exit_velocity = gate_exit_vel

            # Compute current
            if not self._pulse_cut:
                self._coupled_rlc_step(dt, z_along, vel_axial)
                current = getattr(self, '_circuit_I_rms', abs(self._circuit_I))
            else:
                # Switch open: the coil freewheels through the diode and the
                # current decays L/R from whatever it actually was at the cut.
                #
                # This used to re-derive the seed from the UNCOUPLED closed form
                # (_rlc_current), discarding the back-EMF history the coupled
                # RK4 solver had accumulated -- so the current stepped
                # discontinuously at the seam. It was invisible while the cutoff
                # gate sat far downstream (in the 300V run the cut lands 32ms
                # after a ~240us pulse, by which point both seeds are ~0), but
                # the rig cuts AT the current peak, where the two disagree by
                # the full back-EMF contribution.
                # Decay through the FREEWHEEL loop -- the coil and its leads,
                # NOT the discharge loop. The capacitor bank is out of circuit
                # once the switch opens, so its ESR no longer participates and
                # the tail lasts longer than R_total implies. The diode's
                # forward drop is a constant opposing term, so the current
                # reaches exactly zero in finite time rather than trailing off.
                dt_cut = self._sim_time - self._pulse_cut_time
                r_fw = getattr(p, "R_freewheel", p.R_total)
                decay = math.exp(-(r_fw / p.inductance_H) * dt_cut)
                vf = p.diode_vf_V if p.has_flyback_diode else 0.0
                if vf > 0.0 and r_fw > 0.0:
                    offset = vf / r_fw
                    current = max((self._I_at_cut + offset) * decay - offset, 0.0)
                else:
                    current = max(self._I_at_cut * decay, 0.0)
                self._circuit_I = current

            V_cap = self._circuit_Q_cap / (p.capacitance_uF * 1e-6)

        if self._triggered and abs(current) >= 1e-6:
            # Compute EM force via PINN B-field (single graph build per step;
            # dB/dt for eddy braking computed inside from prev_B)
            F_r, F_z_mN, Bz = self._em.compute_force(
                r, z_along, current, prev_B=self._prev_B, dt=dt, vel_axial=vel_axial,
            )
            self._prev_B = abs(Bz)

            # Apply force via PhysX-native API (mN -> force in stage units)
            # PhysX in Kit: stage units = mm, mass in kg, force in mN gives correct acceleration
            F_x_mN = float(F_z_mN * coil_axis_n[0] + F_r * (radial_vec[0] / max(r, 1e-6)))
            F_y_mN = float(F_z_mN * coil_axis_n[1] + F_r * (radial_vec[1] / max(r, 1e-6)))
            F_z_world_mN = float(F_z_mN * coil_axis_n[2] + F_r * (radial_vec[2] / max(r, 1e-6)))

            force_vec = carb._carb.Float3(F_x_mN, F_y_mN, F_z_world_mN)
            pos_vec = carb._carb.Float3(marble_pos[0], marble_pos[1], marble_pos[2])
            self._physx_sim.apply_force_at_pos(self._stage_id, self._marble_prim_id, force_vec, pos_vec)

            # Compute dv for logging/exit velocity estimates only (informational)
            force_N = F_z_mN * 1e-3
            accel_ms2 = force_N / p.marble_mass_kg
            dv_mm_s = accel_ms2 * 1000.0 * dt
            # The coil's impulse over the whole shot, for the sustain record
            # (dv_coil in the twin's terms: the kick before the track takes
            # its share back).
            self._shot_dv_mm_s += dv_mm_s

            # Compute exit velocity directly from impulse (gates can't catch sub-step motion)
            if self._sustain is None and self._exit_velocity is None and abs(dv_mm_s) > 1.0:
                v_approach = self._approach_velocity or 0.0
                self._exit_velocity = v_approach + abs(dv_mm_s)
                boost = self._exit_velocity / v_approach if v_approach > 0 else float('inf')
                carb.log_warn(
                    f"[EM] LAUNCH: dv={dv_mm_s:.0f}mm/s, "
                    f"v_approach={v_approach:.0f} -> v_exit={self._exit_velocity:.0f}mm/s "
                    f"= {self._exit_velocity/1000:.2f}m/s (boost: {boost:.1f}x)"
                )

            # Wire temperature update
            R_now = p.R_dc * (1 + COPPER_TEMP_COEFF * (self._wire_temp - 20.0))
            R_total = R_now + p.esr + p.wiring_resistance
            if p.wire_mass_g > 0:
                self._wire_temp += current ** 2 * R_total * dt / (p.wire_mass_g * COPPER_SPECIFIC_HEAT)

            # Update real-time display
            if self._log_counter % 10 == 1:
                v_in = f"{self._approach_velocity:.0f}" if self._approach_velocity else "--"
                v_out = f"{self._exit_velocity:.0f}" if self._exit_velocity else "--"
                self._realtime_label.text = (
                    f"I: {current:.1f}A | F: {F_z_mN:.0f}mN | "
                    f"V_cap: {V_cap:.0f}V | T: {self._wire_temp:.0f}C\n"
                    f"v_in: {v_in} | v_out: {v_out} mm/s"
                )

            # Log
            if not self._pulse_cut or self._log_counter % 25 == 1:
                carb.log_warn(
                    f"[EM] t={self._sim_time:.4f}s I={current:.1f}A "
                    f"Bz={Bz*1e3:.2f}mT F={F_z_mN:.1f}mN dv={dv_mm_s:.1f}mm/s "
                    f"V_cap={V_cap:.0f}V T={self._wire_temp:.1f}C "
                    f"z={z_along:.1f}mm"
                )

        # Record every physics step (coasting steps included) for CSV export
        vx, vy, vz = (cur_vel[0], cur_vel[1], cur_vel[2]) if cur_vel is not None else (0.0, 0.0, 0.0)
        self._traj_rows.append((
            round(self._sim_time, 6),
            round(marble_pos[0], 4), round(marble_pos[1], 4), round(marble_pos[2], 4),
            round(z_along, 4), round(r, 4),
            round(vx, 4), round(vy, 4), round(vz, 4), round(vel_axial, 4),
            round(current, 4), round(V_cap, 4),
            round(F_z_mN, 4), round(F_r, 4), round(Bz, 6),
            round(self._wire_temp, 3),
            int(self._triggered), int(self._pulse_cut),
        ))
