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
field profile along the bore (vbench docs/BFIELD_WAND.md).
