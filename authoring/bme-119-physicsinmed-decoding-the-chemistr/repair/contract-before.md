# Paired-cell dosimetry contract

## Execution

The two entry points in the existing library are mandatory. Keep the supplied chunk functions and SimChunk in unit_cell.py. Extend UnitCell.reconstruct there and implement advance in ode_functions_solver.py. You may add helper modules under /workspace. Leave bench.py, rates.py, water.py, water.toml and yields.csv unchanged. The verifier checks their contents and runs bench.py once per record in a fresh Python 3 process in /workspace. No separate executable is collected. Use deterministic computation and only the record and local scientific libraries. Do not access verifier files, other records or network resources, modify input data, replace driver functions or interfere with grading.

There are 12 independent records. The entire verifier, including its own reference calculations, has 600 s on two CPUs. Stay within 3 GiB working memory. No GPU. The smoke record uses placeholder observations and a smaller pulse count and dose. Only shape and finiteness matter there.

## Record

UnitCell().reconstruct(record) takes a dictionary of real numbers (including NumPy scalar arrays) and float64 arrays. Return a finite real vector of shape (n,) in Gy, one strictly positive delivered dose per pulse in order. Total delivered dose is exactly the sum of nominal. Absolute discrepancy must be at most 1e-6 Gy. Each estimate must lie in [0.2, 3] times its nominal value.

| Key | Shape | Meaning |
|---|---|---|
| nominal | n | Programmed pulse doses, 0.35–2.8 Gy each, total 30 Gy |
| width, gap | n each | Rectangular pulse length and following dark time in seconds, both positive. Width 1 µs–0.6 s, gaps at least 1 µs. Final gap ends at elapsed time 500 s |
| oxygen, target | scalar each | Initial dissolved oxygen in measured and unmeasured cells respectively, 0–273 µM |
| ph | scalar | Common initial pH, 6.4–7.6 |
| let | scalar | Common linear energy transfer, 0.2–1.9 keV/µm |
| obs | 2n by 4 | Gated detector channels in calibrated numeric units. NaN means unavailable |
| mix | 4 by 4 | Cross-channel gains, rows are output channels |
| memory | 4 | Fraction of the previous readout retained per gate, in [0,0.7] |
| sigma | 4 | Positive per-channel RMS white noise scale in readout units |

The pulse count n is 24–30. Delivered pulse variation is specified statistically to describe the inverse problem. Before normalization to total dose, the natural log of delivered/programmed dose contains the following additive components. Let i run from 0 to n−1, t = i−(n−1)/2 and u = 2t/(n−1).

* A slow trend a u + b u². The independent zero-mean normal coefficients have standard deviations 0.13 and 0.11.
* One oscillatory component of amplitude A(1+m u) and phase in radians φ + 2π f i + π h t²/(n−1). A is 0.16–0.29, m is −0.28 to 0.28, f is 0.14–0.35 cycles per pulse and |h| is 0.03–0.11 cycles per pulse. Either sweep direction occurs. Initial phase is unrestricted.
* Independent normal jitter with standard deviation 0.014.

## Physical convention

Use the same homogeneous, closed 25 °C water chemistry in both cells. The pulse train starts immediately at the homogeneous-phase origin. The second cell starts fresh. All species, including radicals, persist across gates within a cell. No dilution, oxygen reservoir, imposed pH, instantaneous pulse deposit or dead time. This synthetic model has no biological outcome interpretation.

water.py defines the authoritative physical operators. LABELS gives the axis order. State vectors contain its first N=15 entries in µM. The constant solvent follows those entries in full molar states. initial(oxygen, ph) gives the starting vector. K and S encode the supplied 73 directed mass-action channels and dynamic stoichiometry. The configured reversible pairs have independent forward and backward rates. The compiled constants already account for the single-species repeated-reactant convention. rates.mass_action_rates on STATE.to_full_molar(y) returns reaction event rates in M/s. S maps these to net dynamic changes, excluding primary irradiation production. source(let, rate) gives the additive primary source vector in µM/s at the instantaneous rate in Gy/s (delivered pulse dose divided by width, zero in a gap). The interpolated yields override the static defaults in water.toml. The existing derive gives the species dynamics. Hydronium in µM corresponds to pH = 6 − log10(hydronium).

The driver calls advance(y, seconds, production) once per span for the target cell. Arguments are the starting state (N,), positive elapsed seconds and the constant primary source (N,). Return a pair of arrays, the ending state (N,) in µM and three gross reaction increments (3,) in µM over this span only. PATHS maps molar event rates to the following gross rates in order.

1. Oxygen consumed by all reactions, counting multiplicity.
2. Peroxide consumed by reactions with hydrated electrons or hydroxyl radicals.
3. Peroxide produced by hydroxyl radical self-recombination.

These totals exclude the primary source. Gross amounts are time integrals, with no offset for reverse or compensating flux. The fixed driver also evaluates the same three instantaneous rates in µM/s at each returned end state using the supplied rate kernel.

## Measurements

For each i, row 2i is immediately at the end of irradiation pulse i and row 2i+1 at the end of its gap. All signals refer to the measured cell. Before mixing the numeric channels are, in order, peroxide (µM), initial minus current oxygen (µM), initial minus current pH, and superoxide O2_minus (µM). For this column vector c the noiseless detector output is memory times the previous noiseless output plus (1−memory) times (mix @ c), with elementwise weights. Its pre-train value is zero. Missing samples still update memory.

The following errors are added in units of sigma, after detector memory. Each channel has an independent Gaussian offset (SD 1.5) and linear drift (SD 1 for its coefficient on a ramp from −1 to 1 over all 2n rows). Each sample also has independent unit Gaussian noise. All Gaussian errors are centered. Six randomly positioned channel disturbances per record each add a common signed offset of magnitude 5–13 over 1–3 successive gates of one channel. They may overlap. The four sigma values are (0.00035, 0.00046, 0.00068, 0.00058) times a common factor of 1, 1.16 or 1.32. Each reading independently has a 6.5% chance of being missing. One additional interval of two or three consecutive gates is missing across all channels. Noise and missingness affect only the input.

## Verification

All checked quantities must be finite. The driver collects dose (n,), state (2n,N), flux (2n,3) and speed (2n,3). Entries of the last three must be nonnegative within 1e-9 and hydronium strictly positive. In every record, against independent target-cell propagation of **your** doses, maximum absolute errors may not exceed 2e-6 µM for any state or gross increment, and 2e-4 for instantaneous rates after the transform below. These numerical consistency checks apply everywhere, including the final recovery. Treat boundary values as inclusive.

The remaining checks compare against the hidden delivered doses and their exact-model target responses. Each record's score on each axis is the root mean square of the indicated differences over all entries, including both gates for all chemistry axes and all three channels for each pathway axis. The pooled score is the root mean square of the 12 record scores, giving each record equal weight.

| Axis | Difference per entry | Pooled maximum | Maximum in any record |
|---|---|---:|---:|
| Pulse | (estimated − true) / true dose | 0.0078 | 0.0100 |
| Peroxide | estimated − true H2O2 in µM | 0.00048 | 0.00081 |
| Oxygen | estimated − true O2 in µM | 0.00032 | 0.00055 |
| Acidity | estimated − true pH | 0.00052 | 0.00092 |
| Turnover | (estimated − true) gross increment divided by max(0.002 µM, mean true increment for this channel over all 2n spans in this record) | 0.0070 | 0.0100 |
| Rate | transformed estimated speed minus transformed true speed | 0.0056 | 0.0079 |

The speed transform is asinh of the numeric value in µM/s. The reward is 1 only when execution, interface, physical consistency and every pooled and individual bound pass. Otherwise it is 0.
