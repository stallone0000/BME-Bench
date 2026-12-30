# Independent verification of the chest phantom

## Scope and reproducibility

All twelve handoff hashes matched. I found no identifying publication details, usernames, hosts, internal paths, mirrors or URLs in the public files. The authorized ARM64 neuro-signal base inherits root. The contract specifies ordinal matching, fractional deposition, first maxima, units and inclusive limits. No clinical use is implied.

This repair retains the independent blind generator and readout. I froze the revised suite before the new runs and left the solution unopened. The manifest is in `b-controls/freeze.sha256`. Run `sha256sum -c ../../../authoring/bme-123-ieeetmc-radarode-an-ode-embedded-d/b-controls/freeze.sha256` from the task tests directory. No public files changed. The workload uses NumPy seed vectors [716529, k, j] for zero-based regime and recording indices. The independent audit checked dimensions, finiteness, nominal norms, margins, intervals and actuator bounds on all 108 records. Its digest is in `b-controls/audit.log`.

The twelve regimes cover full orientation sweeps, short intervals, long intervals, alternating rhythm and contraction, weak first packets, weak second packets, motion surges, targeted receiver bursts, coincident returns, sweeping echo delays, extreme interval pairs and combined disturbances. Each contributes nine recordings with 32 beats each. Weights are equal per recording. There are 108 joint corruption and interface checks, 60 regime limits, five pooled limits and one integrity check. All 174 must pass. Each child failure or invalid prediction fails its recording and verification continues. An incomplete group fails all five limits with null values and explicit valid and expected counts. The verifier never averages a subset. A failed source check prevents execution. Worker transport failures and watchdog timeouts have separate execution failures.

Only the named source modules enter the temporary package. The verifier checks file types, sizes, marker prefixes and fixed bytes. A separate unprivileged worker forks a fresh child per record, calls both evaluation-mode PyTorch heads under no_grad and returns dense float64 coordinates. The trusted parent computes truth and predictions through its own fixed upstream PQRST ODE and interval-dependent ECG assembly. Workspace predictions have no scoring path. Child RSS polling and wait4 peak checks enforce 3 GiB. The CPU-only worker uses single-thread math. Audit hooks restrict I/O and process creation but do not guarantee containment of arbitrary native code. A 580-second watchdog starts with a zero reward and a failure record.

## Native Docker runs

Harbor 0.28.0 ran with network disabled and zero GPUs. Oracle verification took 84.163757 s and nop took 23.130153 s. Both jobs had zero exceptions. The 600 s timeout gives 7.13× the measured oracle duration. Oracle peak child RSS was 423720 KiB. Jobs are under `synth/b-verify-jobs/bme-123-ieeetmc-radarode-an-ode-embedded-d-{oracle,nop}`.

Both native runs covered 108 distinct recording IDs and all 65 aggregates. The nop child raised NotImplementedError 108 times. All 65 aggregate values are null, with zero valid predictions. Integrity alone passed. The report script checks these receipts, recomputes available means from recording metrics and verifies all oracle margins.
 
## Control matrix

| Run | Passed | Failed | Total | Failed regimes | Reward |
|---|---:|---:|---:|---:|---:|
| oracle | 174 | 0 | 174 | 0 | 1.0 |
| Harbor nop | 1 | 173 | 174 | 12 | 0.0 |
| nop | 1 | 173 | 174 | 12 | 0.0 |
| standalone-bypass | 1 | 173 | 174 | 12 | 0.0 |
| static | 1 | 173 | 174 | 12 | 0.0 |
| strong | 171 | 3 | 174 | 3 | 0.0 |
| partial | 1 | 173 | 174 | 12 | 0.0 |
| crash | 1 | 173 | 174 | 12 | 0.0 |
| nan | 1 | 173 | 174 | 12 | 0.0 |
| dtype | 1 | 173 | 174 | 12 | 0.0 |
| shape | 1 | 173 | 174 | 12 | 0.0 |
| bounds | 1 | 173 | 174 | 12 | 0.0 |
| tamper | 0 | 1 | 1 | stopped | 0.0 |

The four required controls are untouched nop, an independently compilable standalone predictor with a workspace artifact, a uniform timing and neutral shape model, and strong. The independent strong solver uses quiet covariance whitening, dual packet correlations, count-constrained dynamic programming, fractional least squares, three alternating echo fits, Savitzky–Golay orientation smoothing and a shared-angle refit before actuator inversion. The partial probe failed only on drift recording 0 (length 5422). The remaining 107 records produced metrics. All five drift and five pooled values were null. The other 55 aggregate values were computed. This is evolution round zero. The last six probes test exceptions, nonfinite entries, wrong dtype, wrong shape, out-of-range controls and immutable code edits.

For manual reproduction build the environment as `bmebench-b-bme-123-ieeetmc-radarode-an-ode-embedded-d:verify` and run `bash authoring/bme-123-ieeetmc-radarode-an-ode-embedded-d/b-controls/run.sh nop standalone-bypass static strong partial crash nan dtype shape bounds tamper` from repository root. Remove the manual image after replay.

## Accuracy

Margins use 100 × (1 − oracle/ceiling). Timing uses ms and voltage uses mV. Each row compares unrounded per-record means.

| Regime | Axis | Oracle | Strong | Ceiling | Margin |
|---|---|---:|---:|---:|---:|
| drift | R | 0.5392282395593644 | 0.652259800146267 | 0.98 | 44.977% |
| drift | RR | 0.7693884789053332 | 0.9447437841230578 | 1.37 | 43.840% |
| drift | T | 0.6707959112043691 | 0.8388352961685097 | 1.18 | 43.153% |
| drift | wave | 0.007406294749301022 | 0.009463780458120921 | 0.0164 | 54.840% |
| drift | cycle | 0.0016229448243877944 | 0.0020829777474939454 | 0.00296 | 45.171% |
| short_rr | R | 0.6234901387167999 | 0.6980806919172579 | 0.98 | 36.379% |
| short_rr | RR | 0.8920740104064964 | 0.9726423562906655 | 1.37 | 34.885% |
| short_rr | T | 0.721166199497233 | 0.7814859776602919 | 1.18 | 38.884% |
| short_rr | wave | 0.011664760461966696 | 0.013493692338393077 | 0.0164 | 28.873% |
| short_rr | cycle | 0.0018206104320487452 | 0.002083943872509316 | 0.00296 | 38.493% |
| long_rr | R | 0.6467441698499806 | 0.6971132587643717 | 0.98 | 34.006% |
| long_rr | RR | 0.9278515825886875 | 1.0263684997877514 | 1.37 | 32.274% |
| long_rr | T | 0.831309937552763 | 0.9085029903237998 | 1.18 | 29.550% |
| long_rr | wave | 0.006950987845195157 | 0.007772882325258714 | 0.0164 | 57.616% |
| long_rr | cycle | 0.0019324969116196159 | 0.0021519522061244425 | 0.00296 | 34.713% |
| alternans | R | 0.6572113295937126 | 0.7139351099905081 | 0.98 | 32.938% |
| alternans | RR | 0.8922894672770423 | 1.0273868817166616 | 1.37 | 34.869% |
| alternans | T | 0.774439942235502 | 0.8236973909864921 | 1.18 | 34.369% |
| alternans | wave | 0.009621283001670112 | 0.01063446743501633 | 0.0164 | 41.334% |
| alternans | cycle | 0.0020148552630030086 | 0.0022919142491265236 | 0.00296 | 31.931% |
| weak_primary | R | 0.6341111972454097 | 0.6933221631032743 | 0.98 | 35.295% |
| weak_primary | RR | 0.8823173081396076 | 0.9827085237031709 | 1.37 | 35.597% |
| weak_primary | T | 0.7519730245243927 | 0.8273121669460546 | 1.18 | 36.273% |
| weak_primary | wave | 0.007629648523896064 | 0.008497288021120888 | 0.0164 | 53.478% |
| weak_primary | cycle | 0.0017925366773194925 | 0.001998567618895624 | 0.00296 | 39.441% |
| weak_secondary | R | 0.644311772442006 | 0.7618556272871246 | 0.98 | 34.254% |
| weak_secondary | RR | 0.9073746582841535 | 1.090000545897122 | 1.37 | 33.768% |
| weak_secondary | T | 0.7664929708616864 | 0.927414805930259 | 1.18 | 35.043% |
| weak_secondary | wave | 0.009668252487198818 | 0.011519864603856357 | 0.0164 | 41.047% |
| weak_secondary | cycle | 0.0020292850648100224 | 0.002423953474488769 | 0.00296 | 31.443% |
| motion_surge | R | 0.6537535123181697 | 0.7133144453991456 | 0.98 | 33.290% |
| motion_surge | RR | 0.942330549294122 | 1.0302118652136067 | 1.37 | 31.217% |
| motion_surge | T | 0.8159315241140365 | 0.854858229859923 | 1.18 | 30.853% |
| motion_surge | wave | 0.008867074007756461 | 0.01032754647977804 | 0.0164 | 45.932% |
| motion_surge | cycle | 0.002001897388412091 | 0.0023500943335883332 | 0.00296 | 32.368% |
| receiver_bursts | R | 0.5932402752793328 | 0.7945667243583903 | 0.98 | 39.465% |
| receiver_bursts | RR | 0.8564754766644646 | 1.0822966945644596 | 1.37 | 37.484% |
| receiver_bursts | T | 0.6852229601923514 | 1.00568077571873 | 1.18 | 41.930% |
| receiver_bursts | wave | 0.00817484283921923 | 0.011306674784203677 | 0.0164 | 50.153% |
| receiver_bursts | cycle | 0.0017918593919899815 | 0.0024390543415970874 | 0.00296 | 39.464% |
| echo_lock | R | 0.5792174443481605 | 0.6394323877785668 | 0.98 | 40.896% |
| echo_lock | RR | 0.8004247314908897 | 0.8718290883854589 | 1.37 | 41.575% |
| echo_lock | T | 0.6471247216477871 | 0.743353660543949 | 1.18 | 45.159% |
| echo_lock | wave | 0.007907959625105244 | 0.008815619836751727 | 0.0164 | 51.781% |
| echo_lock | cycle | 0.0017154506686989774 | 0.001880211554116271 | 0.00296 | 42.046% |
| echo_sweep | R | 0.6419531506494428 | 0.6926781855540614 | 0.98 | 34.495% |
| echo_sweep | RR | 0.9396903486640008 | 0.9759045623505672 | 1.37 | 31.409% |
| echo_sweep | T | 0.7317097848529632 | 0.812083229200372 | 1.18 | 37.991% |
| echo_sweep | wave | 0.008879289119175543 | 0.009542413870315732 | 0.0164 | 45.858% |
| echo_sweep | cycle | 0.0019240713078391915 | 0.0020732500058933006 | 0.00296 | 34.998% |
| ectopy | R | 0.6329489192994282 | 0.668233737530154 | 0.98 | 35.413% |
| ectopy | RR | 0.8590849975797319 | 0.9095464217308411 | 1.37 | 37.293% |
| ectopy | T | 0.7078984701750543 | 0.775175109796934 | 1.18 | 40.009% |
| ectopy | wave | 0.009023936943442425 | 0.009251261697586837 | 0.0164 | 44.976% |
| ectopy | cycle | 0.001862245464043948 | 0.0019474414773751143 | 0.00296 | 37.086% |
| mixed | R | 0.6038946802332896 | 0.7012294552673722 | 0.98 | 38.378% |
| mixed | RR | 0.8448672589375673 | 1.006479953980762 | 1.37 | 38.331% |
| mixed | T | 0.685706008616315 | 0.8016729512450402 | 1.18 | 41.889% |
| mixed | wave | 0.008234224906155531 | 0.00961029424624453 | 0.0164 | 49.791% |
| mixed | cycle | 0.0018643563109479425 | 0.0022001057689204663 | 0.00296 | 37.015% |
| pooled | R | 0.6208420691279244 | 0.7021684655913746 | 0.83 | 25.200% |
| pooled | RR | 0.8761807390193412 | 0.9933432648120109 | 1.15 | 23.810% |
| pooled | T | 0.7324809546228709 | 0.8416727153650299 | 1.01 | 27.477% |
| pooled | wave | 0.008669046209173525 | 0.010019648841387232 | 0.0116 | 25.267% |
| pooled | cycle | 0.0018643841420934004 | 0.002160288887510765 | 0.00248 | 24.823% |

## Beat-level safeguards

| Run | Maximum absolute R error (ms) | Minimum separation (ms) | Minimum peak ratio | Maximum peak ratio |
|---|---:|---:|---:|---:|
| Limits | 5.25 | 450 | 0.935 | 1.065 |
| oracle | 4.031668572592935 | 522.2573997855019 | 0.9668075778851257 | 1.0431967432610485 |
| strong | 6.548494745600237 | 522.4269589679899 | 0.9348367539672875 | 1.0786787231750277 |

The least accuracy headroom was 23.810% for pooled RR. The maximum absolute R error leaves 23.21% and the largest absolute deviation of the peak ratio from one leaves 33.54% of its allowed 0.065. The minimum spacing exceeds the 450 ms floor by 16.06% of that floor.

## Discrimination and decision

The strong solver meets all 65 average limits. Each failure below breaches both the 5.25 ms timing bound and one side of the allowed peak ratio interval. To reproduce, run the strong control and inspect the zero-based recording in its results file. The seed vector is [716529, k, j].

| Regime | k | j | Oracle max R | Strong max R | Oracle peak ratio range | Strong peak ratio range |
|---|---:|---:|---:|---:|---|---|
| alternans | 3 | 5 | 3.1828374630674716 | 5.731492436661938 | 0.9668075778851257–1.0179084939516718 | 0.9704861586044239–1.0746592823800913 |
| motion_surge | 6 | 5 | 2.1143261367888044 | 6.548494745600237 | 0.9751132837970163–1.0270202423441257 | 0.9781034049292425–1.0786787231750277 |
| receiver_bursts | 7 | 1 | 1.7299478532947887 | 6.056344379692291 | 0.9810762235906274–1.0199988471757884 | 0.9348367539672875–1.0223731075673705 |

All four mandatory controls failed. An earlier pre-repair reference solution passed the original freeze. That historical comparison was outside the four required controls and there is no preceding evolution round.
