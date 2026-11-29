# Frozen prediction: the single coil's kick against bank voltage (the knee)

Written by `python -m launchlab.knee predict` BEFORE the measurement; do not edit by hand.
PCB6L, 14 boards, 5 cans, 1500 us, best fire offset at each voltage. Coil dv in m/s.
Readings of the open physics (docs/LAUNCHLAB.md): A = lag 350 us, force as written;
B = no lag, force x 0.72; C = lag 500 us, force x 1.16.

**Entry speed 0.3 m/s**

| bank V | A | B | C | best offset (A), mm past the face | I_pk A |
|---|---|---|---|---|---|
| 30 | 0.87 | 0.78 | 0.90 | +14.6 | 167 |
| 36 | 1.26 | 1.12 | 1.29 | +14.6 | 201 |
| 40 | 1.55 | 1.39 | 1.59 | +14.1 | 223 |
| 45 | 1.96 | 1.75 | 2.01 | +14.1 | 251 |
| 50 | 2.42 | 2.16 | 2.48 | +14.1 | 279 |
| 55 | 2.91 | 2.61 | 3.00 | +14.1 | 306 |

**Entry speed 0.5 m/s**

| bank V | A | B | C | best offset (A), mm past the face | I_pk A |
|---|---|---|---|---|---|
| 30 | 0.87 | 0.78 | 0.90 | +14.1 | 167 |
| 36 | 1.25 | 1.12 | 1.29 | +14.1 | 201 |
| 40 | 1.55 | 1.38 | 1.59 | +14.1 | 223 |
| 45 | 1.96 | 1.75 | 2.01 | +14.1 | 251 |
| 50 | 2.41 | 2.16 | 2.48 | +14.1 | 279 |
| 55 | 2.90 | 2.60 | 2.99 | +14.1 | 306 |

**Entry speed 0.7 m/s**

| bank V | A | B | C | best offset (A), mm past the face | I_pk A |
|---|---|---|---|---|---|
| 30 | 0.87 | 0.78 | 0.89 | +14.1 | 167 |
| 36 | 1.25 | 1.12 | 1.29 | +14.1 | 201 |
| 40 | 1.55 | 1.38 | 1.59 | +14.1 | 223 |
| 45 | 1.95 | 1.75 | 2.01 | +14.1 | 251 |
| 50 | 2.40 | 2.15 | 2.47 | +13.6 | 279 |
| 55 | 2.90 | 2.59 | 2.98 | +13.6 | 306 |

**Entry speed 0.9 m/s**

| bank V | A | B | C | best offset (A), mm past the face | I_pk A |
|---|---|---|---|---|---|
| 30 | 0.87 | 0.78 | 0.89 | +14.1 | 167 |
| 36 | 1.25 | 1.12 | 1.28 | +14.1 | 201 |
| 40 | 1.54 | 1.38 | 1.58 | +13.6 | 223 |
| 45 | 1.95 | 1.74 | 2.00 | +13.6 | 251 |
| 50 | 2.40 | 2.15 | 2.47 | +13.6 | 279 |
| 55 | 2.89 | 2.59 | 2.97 | +13.6 | 306 |

**Entry speed 1.1 m/s**

| bank V | A | B | C | best offset (A), mm past the face | I_pk A |
|---|---|---|---|---|---|
| 30 | 0.87 | 0.78 | 0.89 | +13.6 | 167 |
| 36 | 1.25 | 1.12 | 1.28 | +13.6 | 201 |
| 40 | 1.54 | 1.38 | 1.58 | +13.6 | 223 |
| 45 | 1.94 | 1.74 | 2.00 | +13.6 | 251 |
| 50 | 2.39 | 2.14 | 2.46 | +13.6 | 279 |
| 55 | 2.88 | 2.58 | 2.96 | +13.6 | 306 |

The model has no knee: from 30 to 55 V (energy x 3.4) reading A's kick grows x 3.33 at
0.5 m/s. The bench's earlier points: U-rig +9 mm, 0.25 m/s: 1.21 / 2.05 / 2.35 m/s at
30 / 39 / 50 V; Mk2 at 53 V: ~2.4 m/s gain (through the lift hill).

Verdict rule (fixed here): r(V) = measured peak / A. low = mean r for V <= 40, high = mean r
for V >= 50. high/low >= 0.85: NO KNEE. high/low < 0.75: KNEE. Between: repeat 50 and 55 V.
