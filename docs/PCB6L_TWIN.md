# PCB6L coil in the twin: first comparison with the bench

Generated 2026-11-08 by `scripts/pcb6l_vs_bench.py` (fire-position scans with
`simulate_shot` on the `vbench_pcb6l` profile; the U-rig flat, the kicker rig at
its 2.5 and 4 deg tilts) and `scripts/pcb6l_report.py`. Bench data: vbench
`pcbcoil/BRINGUP.md` §10 (U-rig) and vbench `logs/map30_b*`, `logs/firepos_base*`
(kicker rig). Coil dv is a shot's dv_true minus the same run coasting.

Summary:

- **Peak gain:** bench / twin = 1.42 (U-rig), 1.16-1.30 (kicker): the twin under-predicts
  about 1.25x, as it did for the R11 coil (1.06-1.35). The vbench `pcbcoil/` model
  (force scale 1.35) over-predicts the same peaks by ~1.4x (vbench `pcbcoil/rerun_6L.py`).
- **Peak position:** the twin's peak is at +14 mm past the entry face at every entry
  speed (-0.6 mm per m/s), as is the pcbcoil model's. The bench's is 6 mm upstream on the
  U-rig (0.25 m/s) and 10-15 mm upstream on the kicker rig (0.85-0.92 m/s). Two
  independent models agreeing points at the rigs' fire-position coordinate (A-to-coil
  distance per build, the kicker's timing of a slowing ball) or physics neither carries
  (e.g. a lag in the ball's magnetisation). Next: measure the kicker's A-to-coil distance.
  **Resolved 2026-11-10 (section at the end): it was the kicker's fire coordinate.
  With the firmware timing fixed the bench sits within ~3 mm of the twin's position.**
  The kicker rows below predate the fixes (the gate opened 10.5 ms late, and the
  deceleration assumed past A was -2.5 m/s^2, physically ~-0.7) and do not stand as positions.
- **Width:** twin 11 mm at half height, bench ~8.5 (U-rig).
- The voltage-sweep ratios (2-2.8) are at +9, on the twin's flank and the bench's peak:
  a position effect, not a scale one.

Report:

```
TWIN (simulate_shot, vbench_pcb6l, no force scale) vs BENCH; coil dv mm/s, offset mm past the entry face

U-rig 30 V / 1500 us, v 0.25:  twin peak +14.5 mm 785 | bench peak +8.4 mm 1112 | ratio 1.42, shift -6.1 mm
  offset       0      3      6      9     12     15     18     21
  bench      302    460    978   1103    799    490     83     -7
  twin        49    105    222    434    688    778    596    229
  twin width at half height 11.0 mm (bench ~8.5)

U-rig voltage sweep at +9, v 0.25: bench / twin
   700 us 20 V:   244 /   123  (1.98)
   700 us 25 V:   377 /   194  (1.94)
   700 us 30 V:   590 /   281  (2.10)
  1500 us 20 V:   330 /   190  (1.74)
  1500 us 25 V:   722 /   298  (2.42)
  1500 us 30 V:  1211 /   434  (2.79)
  1500 us 33 V:  1260 /   528  (2.39)
  1500 us 36 V:  1602 /   632  (2.53)
  1500 us 39 V:  2050 /   747  (2.74)
  1500 us 50 V:  2350 /  1489  (1.58)

kicker 2.5 deg, v 0.85, 30 V: peaks, bench vs twin
   500 us: twin +14.5 mm 401 | bench +1.7 mm 467 | ratio 1.16, shift -12.8 mm
  1000 us: twin +14.3 mm 710 | bench +2.0 mm 906 | ratio 1.28, shift -12.3 mm
  1500 us: twin +14.1 mm 830 | bench +3.6 mm 1079 | ratio 1.30, shift -10.5 mm
  2000 us: twin +14.1 mm 895 | bench +2.3 mm 1098 | ratio 1.23, shift -11.7 mm

kicker 4 deg base, v 0.92, 30 V / 1500 us: twin +14.1 mm 852 | bench -1.3 mm 1055 | ratio 1.24, shift -15.3 mm
```

## Magnetisation lag: ruled out as the cause of the position shift (2026-11-08)



`simulate_shot(mag_tau_us=...)`: the ball's moment relaxes toward chi V B / mu0 with a first-order

lag (`scripts/pcb6l_lag_scan.py`, `docs/pcb6l_lag_scan.json`). Peak position against tau:



```
     0  peak +14.5 mm   785 w8        peak +14.1 mm   830           peak +14.1 mm   852           
  1000  peak +14.6 mm   388 w8        peak +14.1 mm   411           peak +14.0 mm   425           
  3000  peak +14.6 mm   171 w8        peak +14.1 mm   183           peak +14.1 mm   191           
  6000  peak +14.6 mm    92 w8        peak +14.1 mm   100           peak +14.1 mm   104           
 10000  peak +14.7 mm    57 w8        peak +14.1 mm    62           peak +14.1 mm    65           

```

The lag only scales the height: an air-core coil's gradient exists only while current flows
(~1.5 ms gate + ~1 ms tail), so however slowly the ball magnetises, the force stays inside
that window, where the ball moves at most ~2.3 mm. The bench's 6-15 mm upstream shift must be
where the coil's field actually peaks (stack off-centre in the carrier) or where the ball is at
gate-on against the firmware's estimate (detection half-width, timing). Next: measure the DC
field profile along the bore (vbench docs/BFIELD_WAND.md). -- It was the timing; see below.

## The position shift was the kicker's fire coordinate (2026-11-10)

Bench write-up: vbench `pcbcoil/BRINGUP.md` §10, last ten entries. Model numbers
here are vbench's `pcbcoil/rerun_6L.py` (the same coil; its peak +14.0 at 1500 us
sits with the twin's +14.1-14.5). Offsets are mm past the entry face at gate-on,
as above.

**Two firmware errors, both on the bench side.** (1) Until 11-08 the gate opened
10.5 ms after the planned instant (a `gc.collect()` after the trigger wait) --
fixed, now within -0.1..+0.06 ms. (2) The kicker timed the ball from A's last
channel to the fire point assuming -2.5 m/s^2 past A. That number came from the
whole A->B transit, which includes the bore's losses *after* the fire point; on
the 4 deg run the ball actually loses ~0.7 m/s^2 there (gravity 0.49 for a
rolling ball, ~0.2 rolling drag; the returning ball gains the same 0.49 less
0.2 = +0.3, and B's fit measures +0.29). With -2.5 every forward shot landed
further along than planned, slow balls most -- the "upstream shift" above.

**Refit of every logged shot** (vbench `host/refit_decel.py`): each shot
re-timed under a trial true acceleration, the model's dv curve fitted with only
its height and position free (stalls before B censored):

| true deceleration past A | 1000 us shift | 1500 us shift | slow / mid / fast ball |
|---|---:|---:|---|
| -2.5 (the firmware's, until 11-10) | +6.0 | +7.0 | +5.0 / +7.5 / +6.0 |
| -1.0 | +4.0 | +4.0 | +3.5 / +4.0 / +4.0 |
| -0.7 (now the firmware's) | +3.5 | +3.5 | +2.5 / +3.5 / +3.5 |

(+ = bench upstream of the model; 338 forward shots, two on-times.) The speed
dependence that -2.5 put in disappears near -0.7.

**Return leg** (new firmware `retshot`: the ball is kicked out unfired and
the coil fires as it comes back from the far stop at ~0.19 m/s, timed from B).
Its kick peak, zero crossing and strongest braking sit at +13 / +21 / +31.5
from the OUT face against the model's +14.8 / +22.5 / +30.8 -- on it, with the
+0.29 m/s^2 B measures. A field displaced in the rig would show early on one leg
and late on the other; a time lag would scale with speed (0.19 vs ~0.9 m/s).
Neither is there.

**Confirmed on the rig** with the firmware at -0.7: the 1000 us dv zero
crossing at **+17.9** (68 % +17.4..+18.2) against the model's +22.25; it was
+12.5 at -2.5 and +16.9 at -1.0. Also ruled out along the way: the coil itself
(turned end for end, the 1500 us peak moved +3 mm, not the ~+13 a coil-made
asymmetry would give), the driver board's position, the A- and B-to-coil
distances (calipered at 35 mm each, as the firmware assumes; A to the first
copper ~50 mm vs 49.2), and magnetisation lag (above).

**What this means for the twin:** the twin's peak position and the coil's
force profile stand. ~3-4 mm early in the ball's direction is left on both
legs, the size of the bench's station-position uncertainties (a camera check
of A's trip geometry 1.3 mm, calipers ~1 mm, the 5.2 mm detection half-width).
Kicker maps logged before 11-10 are on the -2.5 coordinate; `refit_decel.py`
converts them.

**Height is not settled by this.** The peak-gain ratios in the report above
were taken at the old coordinate. On the refit, the pcbcoil model's height
factor comes out 0.43-0.53 depending on how stalls before B and the roll
baseline are treated (shot scatter ~0.4 m/s). That model's ball is a point
mass; the twin's `simulate_shot` integrates v and omega separately, so its
heights already carry the slide-then-roll factor (~5/7) a kicked ball keeps --
part of why the twin sits under the pcbcoil model. Re-deriving bench/twin height
on the corrected coordinate is the next comparison.
