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

**Consequence.** More fitting of old data will not close the model. The next shots have to be
taken with the position and the current measured on every shot (the coil observer from
2026-11-17 gives position; the shunt channel has to be repaired for current).

## The four measurements (each gets a frozen prediction before it is run)

| # | Measurement | What it decides | How |
|---|---|---|---|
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
