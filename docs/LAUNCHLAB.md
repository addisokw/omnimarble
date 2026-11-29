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

**Consequence.** More fitting of old data will not close the model. The next shots have to be
taken with the position and the current measured on every shot (the coil observer from
2026-11-17 gives position; the shunt channel has to be repaired for current).

## The four measurements (each gets a frozen prediction before it is run)

| # | Measurement | What it decides | How |
|---|---|---|---|
| 0 | The knee: 30 / 36 / 40 / 45 / 50 / 55 V at 1500 us, slow ball (0.3-0.5 m/s), fire offset swept at each voltage, coil observer on, 10 shots a cell | whether the single coil really flattens above 40 V once each voltage has its own best fire position; this decides single coil against multi-stage | the Mk2 circuit or the U-rig; frozen prediction: `docs/PREDICTION_KNEE.md` (reading A at 0.5 m/s: 0.87 / 1.25 / 1.55 / 1.96 / 2.41 / 2.90 m/s) |
| 1 | Coil current I(t) on every shot | whether the circuit model (27.5 uH, 141 mohm, 8370 uF, freewheel through 112 mohm) is right through the tail | repair the J6 shunt channel (dead since 2026-10-16); `host/scope.py` captures; blanks at 20/30/40/50 V x 500/1000/1500/2000 us |
| 2 | Force with no field model: L(x) | the force's shape in position and its size below saturation: F = 1/2 I^2 dL/dx | LCR meter on the stack (1 kHz and 10 kHz), ball on a non-metallic stick stepped 1 mm from -40 to +40 mm; repeat with the LDC sense coils logging |
| 3 | Does the ball slide after the kick? | splits "force scale" from "share kept" (5/7): the bench's dv alone cannot | a ball with a painted dot, phone at 240 fps looking down the exit; spin rate against speed over the first 60 mm; and exit speed from the coil observer inside 30 mm against station B's |
| 4 | Field on the axis | the field map itself, never checked except through the kick | Hall probe (or the phone magnetometer at a calibrated distance) on the bore axis at 1-5 A DC, every 2 mm |

Then a calibration campaign replaces the old sweeps: 30 V, 500/1000/1500/2000 us, fire offsets
-6..+24 in 3 mm steps, coil observer on, current captured, entry speed held slow (0.3-0.5 m/s,
where the ball stays on the floor), 10 shots a cell.

## Next in simulation

- Score `TwinPCB6L` on the same sweeps; add the magnetisation lag as a fitted parameter and see
  whether one time constant explains k(on-time) and the narrow return-leg curve.
- Port the coil force into `experiments/ovphysx` and replay a logged Mk2 lap; it has to
  reproduce the crest airtime (lets go above ~0.94 m/s) and the landing skid (-3 m/s^2).
- The architecture comparison (single coil / multi-stage / iron return / two-switch driver)
  waits for a force model that passes measurement 2.
