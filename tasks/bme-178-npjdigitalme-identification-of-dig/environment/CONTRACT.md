# Biventricular identification contract

## Submission and execution

Replace the implementations in these two source files, each a regular file smaller than 512 KiB. All indices below are zero based except the explicit beat frame coordinate. Data and arithmetic use real binary64.

* `runSim.hpp` includes `model.hpp` and defines `static bool advance(double t, double dt, const Params &p, const double *prev, double *x)`. On success write all 15 state values into the separate buffer x and return true. False signals a failed step, which raises ValueError in simulate. The input buffers are read-only.
* `evaluateModel.py` defines `fit(case)`. Return a finite real vector of shape (11,) convertible to a NumPy float64 array. It is the natural log of the multiplicative correction to each nominal parameter, in `engine.MODS` order. Every component must lie in [−0.30, 0.30]. Use the compiled model in the fit itself on each case. The model evaluation counter must increase during fit before the separate prediction call.

The grader copies only these two submissions into a clean build with the supplied immutable dXdTDAE.m, emit.py, engine.py, bridge.cpp and build.sh. It runs `sh build.sh` (C++17, 60 s build timeout). Additional local files and prebuilt binaries are ignored. Use installed libraries, with no external data or network. The model source is a scalar assignment fragment. The build generates model.hpp and fields.txt from it. No separate interpreter is needed.

Individual temporary files are limited to 64 MiB. Two single-threaded Python workers each process half of the 480 independent cases sequentially. The run is offline under an unprivileged account with read access to the build directory and system libraries. Use no paths outside the build and system libraries, worker communication, task discovery, counter manipulation, input mutation or changes to the bridge or harness. Results must depend only on the supplied case and be deterministic. The internal worker deadline is 550 s from verifier start within a 600 s verifier timeout. Design for two CPU cores and at most 3 GiB total memory. Exceptions, timeouts, invalid outputs and failed physical checks give zero.

## Model and clock

`case['base']` is the complete nominal Params dictionary, with keys as in fields.txt. All nominal values are positive. The unknown true corrections are independent uniforms on [−0.30, 0.30]. The ordered names are

```
k_act_LV k_act_RV k_pas_LV k_pas_RV C_SA C_PA R_SA R_PA R_m_c R_t_c K1
```

`engine.optParams(base,z)` returns a fresh dictionary with each listed parameter multiplied by exp(z[i]). Everything else is known. The result must be positive with K1 < 40 and k_act_LV / k_act_RV ≤ 10. Units are s, beats/min for HR, cm for geometry, µm for sarcomere lengths, mL for volumes, mmHg for pressure and stress, mL/s for flow, mL/mmHg for compliance and mmHg·s/mL for resistance. Reference areas use cm². Activation intervals are fractions of a beat. Vascular volumes are stressed volumes.

`case['init']` is a length-15 vector at the first beat origin. State order is

```
xm_LV xm_SEP xm_RV ym Lsc_LV Lsc_SEP Lsc_RV V_LV V_RV V_SA V_SV V_PA V_PV V_LA V_RA
```

Positions 0–3 are algebraic coordinates. The initial four values give branch information only. The remaining 11 values are exact initial conditions. LV and RV denote left and right ventricle, SEP septum, SA/SV systemic arteries/veins, PA/PV pulmonary arteries/veins and LA/RA left and right atrium. The left cap points along negative x. Septal displacement may have either sign.

Each beat has exactly 96 right-end frames k = 1,…,96 at local t = k dt, dt = (60 / HR) / 96. No frame at zero, warmup, wraparound interpolation, extra samples or padding. At the second beat origin carry the complete last state forward, multiply parameters named in `case['load']` (HR, R_SA and R_PA) by the given positive factors once, and restart the local clock. No observed sample belongs to this second beat.

`model(t,x,p,f,o)` writes 15 residual/rate values and 16 observables. It is authoritative for physical laws, time modulo period, activation boundaries and pressure equality (forward valve branch). A valid interval endpoint satisfies the following discrete specification, where f is evaluated at that same endpoint and time.

* For i = 0,…,3, f[i] = 0.
* For i = 4,…,14, x[i] − prev[i] = dt f[i].

Use the local physical branch continuous from the previous geometry, with the supplied initial geometry as branch anchor at the first frame. If two admissible equilibria compete at the anchor, select the closest geometry by Euclidean distance in cm, breaking exact ties lexicographically in state order. The absolute replay tolerances below govern numerical agreement.

`engine.simulate(p,init)` returns the state and observable matrices of one beat (96 rows). `engine.predict(case,z)` returns both beats stacked in time order, shapes (192,15) and (192,16). Output columns in `engine.CHANNELS` order are

```
P_LV P_RV P_SA P_PA P_LA P_RA V_LV V_RV QIN_LV QOUT_LV QIN_RV QOUT_RV sigma_LV sigma_SEP sigma_RV P_Peri
```

Flow is signed, positive into a ventricle for IN and out for OUT. Negative flow is regurgitation. Stress is the total myofiber stress. P_Peri is external pressure.

## Measurement model

The remaining keys are NumPy arrays. Rows c = 0,…,11 are the first 12 output channels above. Columns j = 0,…,23 are acquisition gates, ordered within each channel. This is an offline fit and the entire recording is available at once.

| Key | Shape | Meaning |
|---|---|---|
| time | 12 × 24 | nominal real-valued frame coordinate |
| value | 12 × 24 | measurement in channel units or NaN for a missing sample |
| sigma | 12 | positive scale in channel units |
| modes | 12 × 24 × 3 | dimensionless calibration responses |
| motion | 12 | signed dimensionless motion sensitivity |

Each instrument has one additive clock offset a uniform on [−2.4, 2.4] and one drift b uniform on [−0.6, 0.6], both in frames. There are three independent instruments with row sets 0–5, 6–7 and 8–11. The actual frame coordinate is time[c,j] + a + b (2j/23 − 1). Coordinates lie in [1,96]. A clean measurement is the linear interpolation of first-beat output c at this coordinate, with integer k selecting row k−1 exactly.

The observed value equals that clean measurement plus sigma[c] times the sum of these dimensionless contributions. Random draws are independent except for sharing and sampling without replacement specified below.

* Independent standard normal error per entry.
* The dot product of modes[c,j,:] with three independent standard normals fixed for row c.
* motion[c] times one standard normal shared across all rows at gate j, independent between gates.
* A temporary zero shift shared in timing by each successive pair of rows (0,1), (2,3), …, (10,11). Its width w is uniform over integers 6 through 10, start s uniform over integers 1 through 23−w. For s ≤ j < s+w the row receives a constant shift with equiprobable sign and magnitude uniform on [6,13], independently drawn for each row. Else the shift is zero.
* Per row, six distinct gate indices are uniformly sampled without replacement. Two get separate impulses with equiprobable sign and uniform magnitude on [9,19]. The other four are missing. Any of the six may fall inside the temporary shift. Missing entries convey no value and leave indices and clock coordinates unchanged.

## Acceptance

Every case must pass an independent two-beat replay at the submitted z. All returned states and outputs must be finite, with maximum absolute discrepancy ≤ 0.0002 in native units over all 192 frames and all columns versus this replay. At every submitted frame x[0] < 0, x[2:15] > 0 and the six intracardiac and arterial pressures are strictly positive. The absolute change in the sum of all eight blood volumes from the supplied initial sum must be ≤ 0.00001 mL at every frame, including after the load change.

The five per-case errors are unweighted arithmetic means of componentwise absolute differences. Parameter error compares z to the true natural log corrections. All other errors compare the verifier's replay at z to the clean true model on the **second beat only**, rows 96 through 191 inclusive, averaged over all 96 rows and all specified columns equally. No alignment, normalization or rounding is applied.

| Error | Components (inclusive) | Pooled maximum | Each regime maximum |
|---|---|---:|---:|
| Log correction | All 11 | 0.055 | 0.066 |
| Pressure (mmHg) | 0–5 | 0.347 | 0.421 |
| Cavity volume (mL) | 6–7 | 1.29 | 1.60 |
| Valve flow (mL/s) | 8–11 | 1.678 | 2.095 |
| Wall stress (mmHg) | 12–14 | 1.81 | 2.206 |

There are 12 hidden regimes of 40 cases each, varying chamber mechanics, pericardial constraint, resistance, compliance, valve disease, rhythm and the loading transition. For each metric, the arithmetic mean across all 480 cases and each separate arithmetic mean across a regime's 40 cases must be ≤ the respective limits. All comparisons use full precision and equality passes inclusive limits. All requirements together earn 1.0. Otherwise the reward is 0.0.
