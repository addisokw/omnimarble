"""The rig scene's PhysX mass must be in the units the extension's forces assume.

The extension applies every force (coil kick, fitted losses, ramp transfer)
in mN on a millimetre stage, i.e. kg*mm/s^2. That is only right when the
stage declares kilogramsPerUnit = 1 and the marble's physics:mass is in kg.
A mass written in grams (8.5) made PhysX see an 8.5 kg ball and every applied
force 1000x too weak: the Kit sustain run of 2026-09-25 logged 0.4 m/s of coil
impulse per shot while the ball's speed did not change.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from rig_profile import load_profile  # noqa: E402

USD = ROOT / "usd"


def _layer_meta(text, key):
    m = re.search(rf"^\s*{key}\s*=\s*([0-9.eE+-]+)", text, re.M)
    return None if m is None else float(m.group(1))


def test_rig_stages_declare_kilograms():
    for name in ("rig_scene.usda", "rig_marble_actor.usda", "rig_track_geometry.usda"):
        text = (USD / name).read_text(encoding="utf-8")
        assert _layer_meta(text, "metersPerUnit") == 0.001, name
        assert _layer_meta(text, "kilogramsPerUnit") == 1.0, name


def test_rig_marble_mass_is_the_profile_mass_in_kg():
    text = (USD / "rig_marble_actor.usda").read_text(encoding="utf-8")
    m = re.search(r"physics:mass\s*=\s*([0-9.eE+-]+)", text)
    assert m, "marble has no explicit physics:mass"
    mass_kg = load_profile(ROOT, "vbench_v0").marble["mass_kg"]
    assert abs(float(m.group(1)) - mass_kg) <= 0.01 * mass_kg


def test_coil_barrel_fills_the_open_span_exactly():
    """The coil barrel must butt against both printed side pieces.

    The side pieces stop at the former's faces (+-22.78). A barrel built to
    the old +-19.98 left a 2.8 mm gap each side that the ball sagged into and
    struck the far lip of, losing ~10% of its speed per crossing.
    """
    pytest = __import__("pytest")
    Usd = pytest.importorskip("pxr.Usd")
    UsdGeom = pytest.importorskip("pxr.UsdGeom")
    stage = Usd.Stage.Open(str(USD / "rig_track_geometry.usda"))
    former = load_profile(ROOT, "vbench_v0").coil["former_length_mm"]
    spans = []
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            lo, hi = UsdGeom.Mesh(prim).GetExtentAttr().Get()
            spans.append((lo[0], hi[0]))
    barrels = [s for s in spans if abs(s[0] + s[1]) < 0.5 and abs(s[1] - s[0] - former) < 0.3]
    assert barrels, f"no mesh spans the {former} mm former centred on the coil: {spans}"
