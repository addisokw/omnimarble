# launchlab: a reliable launcher, designed in simulation first

Status page for the rethink that started 2026-11-29. Goal: simulate designs by the thousand,
build the one the model picks, and have the model say beforehand what the bench will measure.
`launchlab/spec.yaml` says what "reliable" means; this page says where the work stands.

## What exists

| Piece | Where | State |
|---|---|---|
| Reliability spec | `launchlab/spec.yaml` | first draft; values marked ASSUMED to confirm |
| Every bench shot in one table | `launchlab/data/shots.py` -> `results/launchlab/shots.csv` | 3267 passes, 92 files; conditions from a manifest |
| Both shot models behind one call | `launchlab/models.py` | `VbenchPCB6L` pinned to `rerun_6L`; `TwinPCB6L` wrapped, not yet scored |
| Peak-height score per sweep | `launchlab/score.py` | done |
| Shot-by-shot fit with error bars | `launchlab/calibrate.py` | runs; see below for why its answer is weak |
| Design evaluator (stages, banks, lag) | `launchlab/design.py`, `study_stages.py` | pinned to the coil's L, R, peak current and `rerun_6L`; no knee above 40 V |
| Knee: frozen prediction and scorer | `launchlab/knee.py`, `docs/PREDICTION_KNEE.md` | prediction frozen; bench run pending (vbench `host/kneesweep.py`) |
| The kick at the coil's exit, and the Pico's tables | `launchlab/hold_table.py` -> vbench `firmware/borehold.py` | force scale 1.43; scored on 25 shots it was not fitted to (finding 21) |
| Exit speed from the transit time | `launchlab/exit_speed.py` | the model run per kick; one fitted geometric constant (finding 22) |
| The coil as measured, and staged launchers from it | `launchlab/asbuilt.py` | the Mk2's scatter, weak kicks, sag and sensing errors, Monte Carlo (findings 23-24) |

## Findings so far

**1. The 1.35 force scale was most of "the model is wrong".** `pcbcoil.FORCE_SCALE = 1.35` was
fitted on the wound coils. Without it (and with no slip loss), the model's peak dv against the
PCB coil's 20 fire-position sweeps at 30 V: measured/model 0.63 at 500 us, 0.96 at 1000,
0.88 at 1500, 1.06 at 2000 (`python -m launchlab.score`).

**2. What is left moves with on-time, so it is missing physics, not a constant.** Fitted shot
by shot (`python -m launchlab.calibrate`), force scale x share-of-kick-kept is 0.51 at 500 us,
0.72 at 1000, 0.85 at 1500, 0.92 at 2000. Short pulses under-deliver. Candidates: the ball's
magnetisation lagging the field (eddy currents in a conducting ball), the freewheel tail the
shunt never saw, sliding. The twin's 4/5-can scoring saw the same trend ("long-gate excess").

**3. Most existing sweeps cannot calibrate anything to better than ~25%.** At a FIXED fire
offset the kicker's forward shots scatter by 0.2-0.4 m/s on a ~0.65 m/s mean
(`speedmap_1500_off8*`: +8 mm, 1500 us, n 73, sd 0.36-0.41), against 0.07-0.10 m/s for the
same files' unfired rolls. The fit's residual is 0.40 m/s rms and its per-file position shifts
run from -4 to +19 mm. That scatter is the reliability problem in the data: a kicked ball
arrives fast, decelerating hard, at a fire position the firmware of the day placed to several
mm on a steep flank.

**4. One sweep is clean, and the model's shape does not fit it.** `zcross_1000_return_ext`
(return leg, ball at 0.18 m/s, 1000 us): per-offset sd 0.03-0.05 m/s. Best fit k 0.55,
shift +11 mm, rms 0.12 m/s: the measured curve is narrower than the model's and goes negative
by +12 mm where the model is still at zero. A slow ball moves a long way during the pulse, so
this file tests the force's shape in position, which the fast shots cannot.

**5. A candidate for the missing physics: the ball's magnetisation lags the field by
~300-400 us.** Letting the ball's moment follow the field with a first-order lag (the force law
otherwise as written, scale 1.0) changes the model's peak by 0.66 / 0.79 / 0.84 / 0.86 at
500 / 1000 / 1500 / 2000 us for a 300 us lag, and 0.57 / 0.71 / 0.77 / 0.80 for 400 us, against
the fitted 0.51 / 0.72 / 0.85 / 0.92 (rms 0.08-0.09 with no free scale). The eddy-current
diffusion time of a 12.7 mm steel ball is mu sigma a^2 / pi^2: ~290 us at a relative
permeability of 12, as a saturating ball would have. Lag and force scale trade off (500 us with
scale 1.16 fits about as well), so this is a hypothesis with a test, not a result: **a 250 us
pulse should deliver ~0.45-0.55 of the no-lag model's kick, and the L(x) measurement at 1 kHz
against 10 kHz should show the ball's response falling with frequency.** The twin's
`mag_tau_us` already implements it; its lag scan found it scales height and does not move the
peak, which is what is needed here.

**6. A design evaluator exists, pinned to the measured coil.** `launchlab/design.py` builds a
stage from the board's geometry (boards, wiring, cans, volts, on-time) and chains stages. For
the as-built stack: 27.6 uH (LCR 28.6), 112.3 mohm in the pulse (two measured factors: the
coil's pulse resistance is 1.295x ideal copper's, a can is 1674 uF in the pulse), 5.67 A/V
peak (bench 5.6-5.7), and the same kick as `rerun_6L` within 3% (tested). Peak field on the
ball: 0.31 T at 30 V, 0.52 T at 50 V, 0.57 T at 55 V, so 3xB reaches 1.6-1.7 T: the ball is
at the edge of saturation at the top of the voltage range.

**7. One big coil against several small ones, with the boards in hand: no clear winner, and the
model cannot yet say.** `python -m launchlab.study_stages`, ball in at 0.5 m/s, each stage at
its own best position and on-time, three readings of the open physics (A: lag 350 us, force as
written; B: no lag, force x 0.72; C: lag 500 us, force x 1.16):

| 55 V | boards | cans | exit m/s (A / B / C) | bank J | efficiency |
|---|---|---|---|---|---|
| 1 x 14 (as built) | 14 | 5 | 3.59 / 3.21 / 3.72 | 12.3 | 0.61% |
| 2 x 7 | 14 | 6 | 3.76 / 3.38 / 3.89 | 14.6 | 0.57% |
| 4 x 5 | 20 | 8 | 3.96 / 3.61 / 4.08 | 19.6 | 0.47% |
| 6 x 3 | 18 | 6 | 2.20 / 2.07 / 2.25 | 15.0 | 0.18% |

Splitting the same copper into stages gains a few percent of speed for more energy, and many
small stages lose badly: each stage pays its own switch and capacitor resistance, and a short
stack couples less field into the ball. That ranking holds under all three readings. **But the
model has no knee and the bench seems to:** against the U-rig's voltage sweep (slow ball, one
fire offset) the bench is 1.39x the model at 30 and 39 V and 0.97x at 50 V -- its kick grew
x 1.94 from 30 to 50 V where the model's grows x 2.8. Lowering the saturation cap does not
produce that (the lag keeps the modelled magnetisation under it). Whatever flattens the real
coil above ~40 V -- gradual saturation of the real steel, the ball leaving the bore's axis, a
fire offset that was right at 30 V and wrong at 50 -- is exactly what a multi-stage design
would or would not escape. Until it is measured the architecture question is open
(`docs/PREDICTION_KNEE.md` is the frozen prediction, `python -m launchlab.knee score` the
verdict). What the model does support meanwhile:

- ~80% of the bank's energy is heat in the coil's own resistance, not stored field: an
  energy-recovering driver would return little. Copper close to the ball is the lever.
- Stages smaller than ~5 of these boards are not worth building.

**8. The two shot models agree with each other once the slip assumption is set aside.** The
twin's U-rig peak at 30 V / 1500 us is 0.785 m/s with its ball keeping 5/7 of the impulse;
0.785 / (5/7) = 1.10, and the vbench model with no force scale gives 1.09. Same force law,
same field. The bench measured 1.11-1.21 there. So the data favour "no slip loss" over
"5/7" at long pulses -- or a force ~1.4x stronger with the loss. Measurement 3 (does the ball
slide?) decides which, and until then `keep` stays a parameter.

**9. The knee sweep (2026-11-29, kicker rig, 185 shots at 30-55 V, 1500 us): no knee.**
The pre-registered comparison (`python -m launchlab.knee score`: each voltage's best
nominal-offset cell against the model's peak) came out UNCLEAR, high/low = 0.80 -- with cell
scatters of 0.3-1.25 m/s. The cells were smeared: at one nominal offset the gate opened over
~15 mm of ball position. By where each shot really fired (the coil observer;
`python -m launchlab.knee_observed`, written after seeing the data), one scale per voltage and
one position shift:

| bank V | measured / model (reading A) | peak kick: model -> bench |
|---|---|---|
| 30 | 0.93 (0.79-1.05) | 0.84 -> 0.78 m/s |
| 36 | 1.01 (0.79-1.14) | 1.22 -> 1.23 |
| 40 | 0.93 (0.83-1.02) | 1.51 -> 1.40 |
| 45 | 1.15 (1.03-1.21) | 1.91 -> 2.20 |
| 50 | 0.87 (0.64-1.21) | 2.35 -> 2.05 |
| 55 | 0.93 (0.81-1.03) | 2.83 -> 2.64 |

high/low = 0.95 (0.81-1.16): NO KNEE by the frozen rule. The single coil's kick grows x3.4
from 30 to 55 V, as the model says, and the model's HEIGHT is right to ~7-15% with no fitted
force scale (reading A: the physics as written and a 350 us magnetisation lag). The earlier "knee"
was a fire position that was right at 30 V and wrong at 50.

**10. The "position error" is the observer's assumption, and the model's position is right
to ~1-3 mm.** The observer carries the ball from the sense coils to the gate (~38 ms) at station
A's own fitted deceleration: -4.5 m/s2 for these kicked, skidding balls. Under that, the bench's
curve sits 6.4 mm further out than the model's and the 42 braked shots fired at x = -17..+2 mm
-- before the coil's centre, which a symmetric coil cannot do. Carried at -0.7 m/s2 instead
(gravity plus rolling drag; `--decel -0.7`), the shift is 0.8 mm (0.6-1.1), the best fire
offset is +13.3 mm against the model's +13.4, and the braked shots fired at x = -1..+25 mm:
past the centre, where braking has to be. Height under that reading: r = 0.97 / 1.18 / 1.08 /
1.18 / 1.19 / 1.11 at 30-55 V (bench peak 3.1 m/s at 55 V), high/low 1.07 (0.97-1.23): still
no knee. The truth lies between (the skid ends somewhere); -2 m/s2 gives 2.7 mm.

Two things follow, and both correct earlier conclusions:
- **A kicked ball's deceleration inside station A does not carry on past it.** Timing the fire
  on it (`decelmode measured`) waits for a ball that has stopped slowing, and fires LATE:
  the knee sweep ran that way (my choice) and 42 of 185 shots were braked. The 2026-11-17
  result "measured deceleration halves the early bias" was judged by the observer with the same
  assumption built in; re-read at -0.7, the Mk2's fixed timing was -1.2 mm (sd 0.5) at 30 V
  and measured timing +0.4 (sd 1.2), and at 40 V -0.2 (sd 2.2) against +2.8 (sd 2.2). Not an
  improvement. `decelmode` stays on `fixed`.
- **The post-A deceleration, measured from sensors already there** (no room for a third coil:
  CH1 sits right before the launch coil). Station A's last IR gap and the sense-coil pair give
  two speeds ~13 mm apart; their ratio is (1/spacing)(1 + a x 12.75 mm / v^2), so a line
  against 1/v^2 over the sweep's 0.59-1.23 m/s gives the coil spacing and a together:
  spacing 21.34 mm (21.19-21.63; calibrated 21.3) and **a = -1.1 m/s2 (-1.65..0.0)** for the
  kicked balls, where station A's own fit says -4.56. The Mk2's rolling laps: 0.0 (-0.24..+0.30).
  The skid is over by the end of station A. At -1.1 the position shift is ~1.5 mm. Limits: one
  constant a for all speeds, and nothing is measured between CH1 and the gate itself.

**11. What reliability asks of the timing** (model, reading A; the curve's shape is the same
from 30 to 55 V and 0.5 to 2 m/s): the kick is within 10% of its peak over a 4.2 mm window of
gate position and turns to braking 8 mm past the peak. With the gate position scattered by
0.7 / 1.5 / 2.5 mm (sd), exit speed spreads by 1.4% / 6% / 15% and the worst 1% of launches
get 95% / 75% / 43% of the peak. So the spec's +-5% needs ~1 mm or better. The Mk2 at 30 V
(a rolling ball) measured 0.5-0.7 mm; a kicked or airborne ball measured 2.2. **The launcher
is reliable when the ball arrives rolling, and the lever is the approach track, not the coil.**

**12. The kicker session with the observer fixed (2026-11-29, ~390 shots, fixed timing; the
observer now carries the ball at the fixed deceleration).** vbench logs `lag_30v`, `fine_30v`,
`peak_50v`, `lag_50v`, `peak_55v`, `repeat_40v` (+ `_rolls`), COILOBS lines in the console log.
- **Position: the model is right to < 0.5 mm.** 30 V, 53 shots by observed position: peak at
  x = -8.5 mm (model -8.7), kick turns to braking at -0.5 (model -0.7), shift -0.1 (-0.6..+0.3).
  All 170 shots at 30/50/55 V: shift +0.3 mm. Best nominal offset +14 mm, as the model says.
- **There is a magnetisation lag; no-lag is excluded.** 50 V, measured/model at 250 / 500 /
  1500 us: no lag 0.67 / 0.62 / 0.86 (and x0.72 cannot fix a ratio); lag 200 us 0.97 / 0.80 /
  0.95; lag 350 us 1.28 / 1.00 / 1.07. Lag and a force scale trade off: 250 us with x1.04 or
  350 us with x1.14 fit alike; 250 us is flattest over the eight voltage-pulse groups.
- **Height is good to ~+-10%, not better.** "Coil dv" subtracts an unfired roll's loss, and an
  unfired ball loses half its speed from the sense coils to station B (1.00 -> 0.52 m/s). If a
  fast ball loses the same ENERGY instead of the same speed, the kicks are 12-27% lower. Time
  of flight from the gate to B's first beam (1.6 / 3.1 / 3.4 m/s at 30 / 50 / 55 V) supports
  "same speed" (0.3-0.45 m/s lost at every speed). Station B's first gap reads ~20% high at
  every speed, rolls included: the exit piece's geometry, not the ball. 40 V, 100 shots, not
  used in any fit: measured/model 1.00 (lag 250) / 1.09 (lag 350).
- Peak-cell exit speeds at B, ball in at ~1.17 m/s: 3.0 m/s at 50 V, 3.7 m/s at 55 V.

**13. Repeatability on the kicker rig is poor, and it is the ball, not the electronics or the
timing.** 100 shots at 40 V, +14 mm: exit speed spread 17% by time of flight (30% at B's
average), 15 of 100 within +-5% of the median, 12 leaving slower than they entered. The bank
started at 39.52 V (sd 0.02) and dropped 26.09 V (sd 0.06) every shot; the gate was within
14 us of plan. Observed gate position: -1.0 mm, sd 1.7 -- which the model turns into 0.12 m/s
of spread, against 0.60 measured, and position explains 6% of it. (So finding 11's "the lever
is the timing" is only half of it.) With a gentle kick (13 ms, ball at ~0.4 m/s, mostly
rolling) position explains 69-76% of the spread: 2.12 m/s fired at x -16..-12 (6%, n 5), 1.65
at -12..-8, 0.59 at -8..-4. **A skidding ball carries a random loss no timing can remove; a
rolling ball's exit speed follows where it was when the gate opened.**

**14. Timing from station A fails for a slow ball.** At 0.4 m/s the wait from A is 150-290 ms
and 110 ms from the last sense coil; 1 m/s2 of unknown deceleration over 110 ms is 6 mm. The
fixed -0.7 fired 5-8 mm late (every ball thrown back) and the slow-ball curve reads ~6 mm early
of the model -- the same error inside the observer's own carry. Rolling balls seem hardly to
decelerate after A on this rig (and on the Mk2: 0.0, -0.24..+0.30). Firing from the second
sense coil (26.6 mm before the face) is the fix worth building; the kicker rig cannot supply a
rolling ball at speed, so the rolling-ball repeatability test belongs on the Mk2.

**15. Firing from the second sense coil (`coiltrig`, vbench firmware, 2026-11-29).** Station A
arms the shot and stays the deadline and fallback; the gate time comes from CH1's centre, the
speed between the two coils, and a 40.6 mm carry at `COILTRIG_DECEL_MPS2`. On the kicker rig at
40 V, +14 mm:
- Fast ball (20 ms kick, ~1.0 m/s), alternating shots, 16 each: station A timing 2.30 m/s
  (time of flight), spread 14%, 8 of 16 within +-10%; coil trigger 2.57 m/s, 11%, 13 of 16.
- Slow ball (13 ms kick, 0.43 m/s): station A timing threw back 9 of 10; coil trigger 30 of
  30 through, 1.93 m/s at station B, spread 21%, 8 of 30 within +-10%.
- The carry's deceleration decides a slow ball's shot (107 ms from CH1 to the gate): -0.7 m/s2
  fired late (0.7 m/s out), 0 gave ~2.0, +0.7 fired early (1.6). Default now 0.
- **~20% spread remains with the ball arriving at 0.427 m/s +- 3%,** tracking nothing the board
  measures: the random part is after the last sense coil (the last 40 mm, or the bore), on this
  rig. Plain forward shots only so far; circuit mode (the Mk2) is next.

**16. The Mk2 circuit with the coil trigger (2026-12-05; new P3/P4 fitted).**
- **The +8 mm offset only ever worked because station A's timing runs late.** For a 0.4 m/s
  rolling ball A fires 6-12 mm after its aim point. The coil trigger hits the aim point
  (0.1-0.4 mm by the observer), so at +8 it fired on the weak early flank (3 laps from 7
  kicks) and at +14 -- the kicker session's peak -- it made **20 laps from 20 kicks at 30 V,
  twice.** A's timing at +14 lands at or past the coil's centre and brakes the ball.
- **Spread with a rolling ball (30 V, entry 0.36-0.41 m/s): ~1-2% at the coil's exit,**
  inferred: station B is past the lift hill and reads 10-22% spread there; with the climb
  taking the same energy every lap and an exit of ~1.2 m/s that is 1.1% and 2.1% (0.9% and
  1.4% once entry speed is taken out). Not a direct measurement. Against 17-20% on the kicker
  rig: the skid, not the bore.
- **40 V: the ball holds the track through the new P3/P4** (about 45 laps, up to 1.9 m/s at B).
  The lap does not settle (entry 0.3-1.4 m/s), a ball arriving above ~1.1 m/s is skidding
  again (-4 to -5 m/s2 through A), and station B misses about one lap in five. The three
  first kicks from a hand-set rolling ball gave B 1.01 / 1.32 / 1.16 m/s: roughly +-7% at the
  exit, n = 3.
- **Ten single kicks at 40 V, each from a hand-set ball (`circuit 2000 1`, +14 mm, coil
  trigger): ~5% at the exit, an upper bound.** In: 0.349 m/s (sd 3.7%), rolling (-0.59 to
  -0.68 m/s2 through A), fired 0.13 mm before the aim point (sd 0.03), bank 38.95 V (sd 0.02).
  At B: 1.13 m/s, sd 11% (0.89-1.31), tracking neither entry speed (r +0.11) nor the bank.
  Through the climb that is ~1.6 m/s at the exit, sd 5.1% (4.4-5.8% with the climb's cost
  varied 25-30% either way). It includes B's own error (3-4 of its 5 channels on every lap)
  and whatever the crest takes from a 1.6 m/s ball, so the kick's own spread is this or less.
  **Against the spec (+-5% on 99.5% of launches needs sd under ~1.8%): 30 V is there by the
  inferred figure, 40 V is not shown.** Kicker rig, skidding ball: 17-20%; so most of that was
  the skid. Separating the coil from the crest and from B at 40 V needs a speed reading at the
  coil's exit, before the hill: a second sense-coil pair on the exit side, which the Top
  Thrill 2 backward launch needs anyway. (The record is in vbench logs/console.log, 2026-12-05;
  there is no CSV.)
- The trigger's fit needs 5.5-8 ms at 0.7-1.1 m/s; above ~1.1 m/s there is no time and the
  shot goes on A's plan (on time). Above ~1.3 m/s A's own computation (~30 ms) runs out too.
- The firmware observer misread 3 of 20 slow laps (its peak finder; fixed) -- the trigger was
  right on every pass against a full-precision fit of the raw samples.

**17. The spec in bench terms** (`python -m launchlab.reliability`; the calibrated model, lag
300 us; 20000 launches a row; tolerance about the median launch). Two scatters decide it: where
the ball is when the gate opens (the trigger), and what the same pulse at the same place gives
(the ball). The bank is not one of them (0.05 %).
- **99.5 % within +-5 % needs the fire position to ~0.5 mm (1 sigma) AND the kick to ~1.9 %.**
  At 1 mm of position scatter it fails whatever the kick does: the peak is only 4 mm wide at
  90 %, and the worst 0.5 % of launches fall to 87 % of the speed. Aim AT the peak (+14.5 mm at
  40 V); 1.5 mm early is worse for spread, not safer.
- Position alone, 40 V, at the peak: 0.2 mm -> 0.2 % spread; 0.5 -> 0.7 %; 1.0 -> 2.4 %;
  2.0 -> 8.3 %; 3.0 -> 16 %.
- The bench's cases through the same model: kicker rig, station A timing, skidding (2.1 mm,
  17 %): 31 % within 5 % (measured 15 of 100 -- a slow tail the model has no cause for). Mk2
  30 V, sense-coil trigger, rolling (0.5 mm, 1.5 %): 97.5 %. Mk2 40 V hand-set (0.5 mm, 5 %):
  76 %. The bore-board trigger if it does what the desk test says (0.3 mm) with a rolling
  ball's kick (1.5-2 %): 99.4-99.9 % at 40-55 V.
- An uncompensated entry speed passes straight to the exit (the kick hardly depends on it):
  0.05 m/s is 2.6 % of exit at 40 V, 3.7 % at 30 V. The pulse has to be chosen from the
  measured entry speed, or the approach made repeatable to ~0.02 m/s.

**18. What Top Thrill 2's launches ask of the bank** (`python -m launchlab.tt2`; game speeds at
1:350 scaled as sqrt(length); 1500 us; peak kick):

| scale | launch 1 | launch 2 | launch 3 under the hat | launch 3 over the top | 2 -> 3 gap |
|---|---|---|---|---|---|
| 1:350 | 37 V | 31 V | 48 V | 54 V | 0.80 s |
| 1:530 | 33 V | 28 V | 43 V | 49 V | 0.65 s |
| 1:700 | 31 V | 26 V | 40 V | 45 V | 0.57 s |

All inside 55 V on the model -- over the top at 1:350 with 1 V to spare, which the +-10 % on
the model's height does not cover. The bank is back to 96 % in ~0.55 s after a pulse (22 ohm,
tau 0.19-0.21 s measured on the Mk2 laps, 2026-12-05), inside every gap but only just at 1:700.
One supply voltage serves all three: launch 3 sets it, launches 1 and 2 take shorter pulses.
What the table does not show is finding 17: three launches in a row, each needing its window.

**19. The lag is not pinned, and a first-order lag is not the whole story** (`python -m
launchlab.lagfit`, 255 kicker-session shots placed by the sense coils). The lag and the force
scale trade off on a 1500 us pulse, so the scale was fitted on the 1500 us shots alone and the
shorter pulses predicted from it:

| lag | scale (1500 us) | measured / predicted: 250 us | 500 us | 1000 us |
|---|---|---|---|---|
| 200 us | 1.02 | 0.89 | 0.77 | 0.82 |
| 300 us | 1.10 | 1.00 (0.80-1.16) | 0.84 (0.72-0.93) | 0.84 (0.75-0.94) |
| 400 us | 1.20 | 1.09 | 0.89 | 0.86 |
| 600 us | 1.40 | 1.23 | 0.98 | 0.90 |

No lag makes every pulse length right: 250 us wants ~300 us (185-415), 500 us wants ~600, and
1000 us is 10-18 % low at all of them. A switching dead time does not rescue it (75 us of it
puts 250 us 40-90 % high). So:
- **At 1500 us -- the operating point -- the model with lag 300 us and force x 1.10 is the
  calibration** (position shift +1.0 mm), good to the +-10 % of finding 12.
- **Between 500 and 1000 us the model reads ~15 % high.** Anything that sets the kick by
  pulse length (circuitspeed, Top Thrill 2's launches 1 and 2 from one supply voltage) needs
  the bench's own pulse-length map at that voltage, not this model.
- What a better model needs is the current: with the shunt dead, the pulse's real shape has
  never been seen on these shots, and a rise slower than the series-RLC's would look like this.
  (`reliability.py` and `tt2.py` use lag 300 us at x 1.00: their voltages are ~5 % of kick
  conservative at 1500 us.)

**20. The unknown factor is the skid: the coil pushes 1.43x harder than `design` assumed, and the
ball gives 2/7 back spinning up** (vbench `logs/bore_kicks_2026-12-21_23.csv`, 826 kicks on the
Mk2 with a bore board each side of the coil; `python -m launchlab.hold_table --check`). The exit
board reads the ball as it leaves the coil, still skidding. Against 234 kicks at 18-48 V,
400-2000 us and fire offsets +12 and +14, measured / `design.stage_kick` (lag 300 us) is 1.43 at
EVERY condition at force scale 1.0, and within a few per cent of 1 at 1.43. 1.43 is 7/5: the
kicker session's calibration (finding 12) was to speeds downstream, where the ball rolls and has
kept 5/7. This is measurement 3's question answered without a camera, and finding 1's "bench is
0.55-0.75 of the model" is 5/7 times 1.17/1.35. `rerun_6L` at scale 1.0 is 15 % low and, having
no lag, wrong in shape at short pulses (measured / model 0.87 at 400 us, 1.14 at 1200).

**21. The model predicts shots it was not fitted to** (2026-12-23, 25 single shots, hand-rolled
in at 0.24-0.31 m/s, +12 mm; predictions written down first). Measured / model, typical:

| Bank | 400 us | 600 | 800 | 1000 | 1200 | 1600 | 2000 |
|---|---|---|---|---|---|---|---|
| 27.9 V (3 shots each) | 0.86 | 0.97 | 1.03 | 0.97 | 1.01 | | |
| 47.7 V (2 shots each) | 1.04 | | 0.95 | | 0.99 | 0.97 | 1.00 |

Within 6 % everywhere but 400 us at 28 V (14 % low on three shots, one of them a weak kick). At
38 V the kick is 0.51 m/s at 400 us, 1.68 at 1200 and flat at ~1.9 from there to 2000 us while
the bank is drained from 15.7 to 7.5 V: the model has the same shape, 5-9 % high above 1200 us.
Voltage, slow entry, 2000 us: 0.40 / 1.08 / 1.9 / 3.25 m/s at 18.3 / 28.5 / 38.5 / 48.4 V: no
knee to 48 V at the coil's exit. (The knee in finding 14 was read downstream.)

**22. Neither exit-speed measure is clean; the transit time is the better one**
(`python -m launchlab.exit_speed`). The exit board's speed is its pulse's width at half height;
kick to kick that width is off by ~4.5 % for reasons that are not the launcher (the pulse changes
shape; with station B as referee a fifth of its residual variance is real). The time from the
gate to the middle of the exit pulse does not depend on the width: the model is run per kick
over force scales and the measured time picks one. One fitted number (the pulse's middle comes
0.46 mm before the board's plane) gives transit / width = 1.00 over 260 kicks and 0.96-1.01 in
each of 16 conditions. A closed form reproduces the model run to 0.05 % and is on the Pico
(`borehold.py` TC). At +12 mm / 28 V / full pulse, entry speed allowed for: width 5.3 %, transit
2.5 %, station-B-confirmed real part 1.5-2.2 %. It under-reads a loss that comes late in the bore.

**23. The Mk2's coil as built** (`python -m launchlab.asbuilt`; vbench HANDOFF.md). With the stack
clamped hard (28.4 uH / 112 mohm), the coil in its cradle and the gate at +12 mm (within 0.1 mm):

- the kick's own scatter is 3.4 % of the kick (0.036 m/s on 1.07);
- now and then a kick loses part of itself (median 28 %, up to 75 %) late in the bore, in the
  stack's exit half. How often is not one number: none in 100, then 6 in 100, same settings, ten
  minutes apart; 7 in 290 at +12, 8 in 89 at +14. Not explained; nothing before the kick marks it;
- the windings warm ~20 K over 200 kicks at one every 4 s and the kick sags 4.5 %, most of it in
  the first hundred;
- a weak kick at 28 V leaves at 1.0-1.2 m/s and the Mk2's lift wants 1.2: about 1 launch in 60
  stalls, as the bench shows.

One coil, the speed hold picking the on-time from the ball's entry speed: 84 % within +-5 % as
built, 95 % with the entry speed known to 1 % and no weak kicks at all. **The kick's own 3.4 %
caps a single coil at about 95 %: removing the weak kicks would not have met the spec.**

**24. Staging meets the spec's direction, and sensing is what it needs**
(`python -m launchlab.asbuilt --scan`; weak kicks 1 in 41 at every coil):

| To | Coils | Banks, V | Within +-5 % | 1 in 200 is slower by |
|---|---|---|---|---|
| 2.5 m/s | 1 | 44 | 86 % | 31 % |
| | 2 | 28, 32 | 97 % | 16 % |
| | 3 | 28, 24, 20 | 98.7 % | 7 % |
| | 4 | 28, 20, 20, 20 | 99.0 % | 6 % |
| 3.2 m/s | 1 | 50 | 86 % | 33 % |
| | 4 | 28, 24, 24, 20 | 99.3 % | 5.5 % |

A small held kick after the main one has small errors of its own and makes up a weak kick before
it. It needs its entry speed to ~1 %: one bore board gives 8 % (measured: single boards against
board-to-board timing, +-8 %), and with 8 % a second coil is worse than none (63 %). Two boards a
coil apart give 0.6-1.3 % at 2.1-2.5 m/s and 0.2 % at 0.34 (ten unfired rolls on the Mk2, the
ball timed between the entry and exit boards at four levels of each pulse's rising side). The
scan's choice of voltages is crude (the lowest that puts the kick mid-range); headroom to make up
a weak kick wants more, and that is the optimiser's job.

**Consequence.** More fitting of old data will not close the model. The next shots have to be
taken with the position and the current measured on every shot (the coil observer from
2026-11-17 gives position; the shunt channel has to be repaired for current).

## The four measurements (each gets a frozen prediction before it is run)

| # | Measurement | What it decides | How |
|---|---|---|---|
| 0 | The knee: 30 / 36 / 40 / 45 / 50 / 55 V at 1500 us, slow ball (0.3-0.5 m/s), fire offset swept at each voltage, coil observer on, 10 shots a cell | whether the single coil really flattens above 40 V once each voltage has its own best fire position; this decides single coil against multi-stage | the Mk2 circuit or the U-rig; frozen prediction: `docs/PREDICTION_KNEE.md` (reading A at 0.5 m/s: 0.87 / 1.25 / 1.55 / 1.96 / 2.41 / 2.90 m/s) |
| 1 | Coil current I(t) on every shot | whether the circuit model (27.5 uH, 141 mohm, 8370 uF, freewheel through 112 mohm) is right through the tail | repair the J6 shunt channel (dead since 2026-10-16); `host/scope.py` captures; blanks at 20/30/40/50 V x 500/1000/1500/2000 us |
| 2 | Force with no field model: L(x) | the force's shape in position and its size below saturation: F = 1/2 I^2 dL/dx | LCR meter on the stack (1 kHz and 10 kHz), ball on a non-metallic stick stepped 1 mm from -40 to +40 mm; repeat with the LDC sense coils logging |
| 3 | (ANSWERED 2026-12-23, finding 20: it does; the exit board reads 7/5 of the rolling speed) Does the ball slide after the kick? | splits "force scale" from "share kept" (5/7): the bench's dv alone cannot | a ball with a painted dot, phone at 240 fps looking down the exit; spin rate against speed over the first 60 mm; and exit speed from the coil observer inside 30 mm against station B's |
| 4 | Field on the axis | the field map itself, never checked except through the kick | Hall probe (or the phone magnetometer at a calibrated distance) on the bore axis at 1-5 A DC, every 2 mm |

Then a calibration campaign replaces the old sweeps: 30 V, 500/1000/1500/2000 us, fire offsets
-6..+24 in 3 mm steps, coil observer on, current captured, entry speed held slow (0.3-0.5 m/s,
where the ball stays on the floor), 10 shots a cell.

## Next in simulation

- Score `TwinPCB6L` on the same sweeps; add the magnetisation lag as a fitted parameter and see
  whether one time constant explains k(on-time) and the narrow return-leg curve.
- Port the coil force into `experiments/ovphysx` and replay a logged Mk2 lap; it has to
  reproduce the crest airtime (lets go above ~0.94 m/s) and the landing skid (-3 m/s^2).
- The architecture comparison (single coil / multi-stage / iron return / two-switch driver):
  a first staged scan is in `asbuilt.py --scan` (finding 24). An optimiser over stage count,
  voltages, kick sizes and headroom, scored with the measured imperfections, is the next piece;
  measurement 2 would still say whether 1.43 is physics or a fit.
- On the Mk2 before a second coil exists: the two-board speed (entry board to exit board) in the
  firmware, read at full rate, as the input a trimming coil would need.
