"""launchlab.knee: the verdict rule on synthetic sweeps (a scale is not a knee; a flattening is)."""
import os

import pytest

from launchlab import design as D, knee

pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(D.VBENCH, "pcbcoil")),
                                reason="omnimarble-vbench not checked out beside this repo")
OFFS = (4.0, 8.0, 12.0, 16.0, 20.0)
HEADER = ("offset_mm,centre_x_mm,on_us,base_v_in,base_dv_mm_s,shot_v_in,shot_dv_mm_s,"
          "coil_dv_mm_s,baseline,shot_va_end,coil_dv_edge_mm_s")


def _write(tmp, factor_of_v):
    logs = tmp / "logs"
    logs.mkdir()
    for V in (30.0, 40.0, 50.0, 55.0):
        peak = knee.model_peak(V, 0.5, "A")[0]
        rows = [HEADER]
        for o in OFFS:                       # a curve peaking at +12, three shots a cell
            shape = 1.0 - 0.08 * abs(o - 12.0)
            for j in range(3):
                dv = 1000.0 * peak * shape * factor_of_v(V) * (1 + 0.01 * (j - 1))
                rows.append("%g,%g,1500,0.5,0,0.5,%0.1f,%0.1f,shared,," % (o, o - 22.78, dv, dv))
        (logs / ("knee_%gv.csv" % V)).write_text("\n".join(rows) + "\n")
    return str(tmp)


def test_a_constant_scale_is_not_a_knee(tmp_path, capsys):
    assert knee.score(_write(tmp_path, lambda V: 0.8)) == 0
    assert "NO KNEE" in capsys.readouterr().out


def test_a_flattening_is_a_knee(tmp_path, capsys):
    assert knee.score(_write(tmp_path, lambda V: 1.0 if V <= 40 else 0.65)) == 0
    assert "->  KNEE" in capsys.readouterr().out
