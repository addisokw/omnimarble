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
