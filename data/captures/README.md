# Scope captures (Siglent SDS1202X-E via host/scope.py, omnimarble-vbench)

Columns: `t_s, i_A, v_bank_V`. Trigger on the bank edge (CH2 falling),
centred, 7 ms window, boxcar-averaged to ~2800 rows. `i_A` is the J6
shunt current (0.2 mV/A) -- the shunt is in the FET source leg and NEVER
sees the freewheel tail (TWIN_AUDIT S-9); integrals are shunt-visible only.

| file | date | bank | notes |
|---|---|---|---|
| scope_3can_10v_700.csv | 2026-08-29 | 9.65 V | blank |
| scope_3can_49v_{400,700,1500}.csv | 2026-08-29 | 49.15 V | blanks; tau=275 us tail fitted from these + marble dv |
| scope_3can_30v_700.csv | 2026-09-09 | 29.45 V | blank; 30 V injected prediction 69.6 -> measured 73.3 |
| scope_4can_49v_{400,700,1000,1500}.csv | 2026-09-24 | 49.8 V | blanks, 100 ohm charge resistor |
| scope_4can_22ohm_blank_49v_700.csv | 2026-09-24 | 49.77 V | blank after the 22 ohm swap (inert to the pulse) |
| scope_4can_marble_plus9_49v_700.csv | 2026-09-24 | 49.30 V | FIRST marble-shot capture, +9 offset; early slope -4.4% vs blank |
| scope_5can_49v_{400,700,1000,1500}.csv | 2026-09-24 | 49.8 V | blanks, 22 ohm resistor, PSU 1.0 A |
| scope_5can_marble_fwd_kick1_49v_1500.csv | 2026-09-25 | 49.73 V | marble, first forward kick of a sustain run at 0.85 m/s; early slope -2.7% -> ball at x ~ -17.2 mm |

| scope_r11_5can_{10,20,30,40,50}v_{700,1500}.csv | 2026-09-27 | 9.96-49.79 V | NEW COIL (R11 two-layer, 44.1 uH / 164.5 mohm), blanks, 5 cans; 8 of 10 points (20 V and 40 V at 1500 us missing). Scored in `docs/PREDICTION_R11_COIL.md`. Earlier 10 V / 700 us attempts read the shunt wrong (probe off J6 pin 1) and were discarded. |

Scoring and injected predictions: `docs/PREDICTION_45CAN.md`.
