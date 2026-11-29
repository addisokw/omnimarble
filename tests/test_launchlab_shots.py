"""The unified shot table (launchlab.data.shots): every log lands, with its conditions."""
import os

import pytest

from launchlab.data import shots

pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(shots.VBENCH, "logs")),
                                reason="omnimarble-vbench logs not checked out beside this repo")


def test_every_log_has_a_manifest_entry(tmp_path):
    rows, skipped, unknown = shots.build(out=str(tmp_path / "shots.csv"))
    assert unknown == []
    assert len(rows) > 3000


def test_conditions_are_complete(tmp_path):
    rows, _, _ = shots.build(out=str(tmp_path / "shots.csv"))
    for r in rows:
        assert r["rig"] in ("urig", "kicker", "mk2", "flat") and r["coil"] in ("r15", "r11", "pcb6l"), r["source"]
        assert r["cans"] and r["bank_v"] is not None, r["source"]
    sus = [r for r in rows if r["rig"] == "urig"]
    assert {r["leg"] for r in sus} == {"fwd", "ret"} and all(r["bank_v_src"] == "row" for r in sus)


def test_sustain_coil_by_date():
    assert shots.sustain_coil("2026-09-25") == "r15"
    assert shots.sustain_coil("2026-09-27") == "r11"
    assert shots.sustain_coil("2026-10-20") == "pcb6l"


def test_knee_files_take_their_voltage_from_the_name():
    c = shots.conditions("knee_45v_2.csv")
    assert c["bank_v"] == 45.0 and c["coil"] == "pcb6l"
