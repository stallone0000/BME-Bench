# Role B independent verification

**Decision — needs_a_repair.** The unclipped classical estimator scores 1.0 on the frozen suite. It passes every record gate and every regime limit. Its pooled R, T, continuous ECG and cycle errors are lower than the oracle's. The archived winner fails, but its failure and the clipped strong control's failure do not establish adequate discrimination.

## Counterexample and repair

Compare b-controls/joint.py with b-controls/unclipped.py. Replace `x = np.clip(W@x,-5,5)` with `x = W@x`. Keep every other line, including the second head in apply.py, unchanged. This preserves large signal amplitudes after covariance whitening. On the same 3,456 beats the change reduces the pooled R error from 3.9439888980393145 to 0.8041845327056839 ms and changes the result from 101/174 to 174/174. The control uses only the supplied observations and calibration. Replay with the unclipped argument below. Keep this passing variant as a regression control.

Interval timing separates the estimators on this sample. A candidate every-regime RR ceiling of 1.32 ms would leave 20.2% margin against the worst observed oracle mean of 1.05336 ms and reject the unclipped control on echo (1.62586 ms) and combined (1.43674 ms). This is a retrospective calculation only. Validate the revised task on independent seeds and the author's calibration range before adopting any ceiling. The contract leaves signal and interference strengths open. Specify realistic ranges and test both estimators across them, especially where a delayed return overlaps a weak secondary packet. The current frozen tests and public limits remain unchanged.

## Independence and implementation

All 12 public hashes matched. The public text and filenames revealed no identifying citation, upstream URL, user, host or mirror. The Dockerfile inherits root from the authorized ARM64 neuro-signal image. The contract fixes the fractional response, row correspondence, cycle extrema, taper, score reductions and inclusive limits. No ambiguity affected scoring. The numerical task uses the supplied PQRST equations and Euler solver directly. No GPU is requested.

I moved the existing suite unopened to the private preblind-tests directory. The replacement suite was frozen in b-controls/freeze.sha256 before running Harbor or examining previous controls. I did not read solution sources. The grader copies only the six named modules, validates their hashes or exact prefixes and constructs a separate trusted readout from the immutable bytes. A fresh unprivileged fork calls both heads once per recording under no_grad in evaluation mode. Landlock and seccomp restrict file access, process creation and communications. Only fixed-size numeric output crosses back. The parent checks the worker peak RSS, coordinates and all waveform metrics. A timeout or crash defaults to zero. Peak RSS includes the Python stack and excludes the separate scoring process.

## Workload

The generator uses NumPy seed vector [3691703, regime index, replicate index] with zero-based indices. Each regime has nine 32-beat recordings. The runs stress fractional timing, short intervals, long intervals, alternans, gain extremes, changing orientation, receiver heterogeneity, correlated motion, subset bursts, unpaired reflections, residual respiration and combined disturbances. Each calibration varies phase and polarity by channel and couples both amplitudes to orientation. The generator uses the public linear fractional deposition and shared gain. Noise and calibration strengths are independent design choices because the contract specifies no noise distribution. All 108 passed b-controls/bounds.py.

The private standalone estimator leaves the required heads untouched. The static control uses uniform times and neutral morphology. The archived winner uses quiet covariance whitening, dual matched filters, count-constrained dynamic programming, fractional least squares and delay/ratio inversion. The new strong control extends that estimator with a shared orientation fitted to both vibrations, local polynomial smoothing and a second fractional amplitude fit conditioned on the resulting orientation. The unclipped variant removes just the five-standard-deviation clipping step from the strong control. The two heads split the physical fit from the actuator inversion. Additional malformed-output probes for NaN, float32, incorrect shape, out-of-range controls, an exception and a modified fixed module all scored zero.

## Reproduction

From the repository root set the following variables and run the commands on the same offline host.

```bash
id=bme-123-ieeetmc-radarode-an-ode-embedded-d
b=authoring/$id/b-controls
sha256sum -c "$b/freeze.sha256"
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash "$b/replay.sh" nop standalone-bypass static archived strong unclipped
docker rmi -f bmebench-b-$id:verify
bash "$b/harbor.sh" oracle nop
python3 "$b/report_metrics.py"
```

Harbor evidence is under synth/b-verify-jobs in the task-specific oracle and nop directories. Manual evidence is under b-controls in each control's results.json and reward.txt. The margin for an error is 100 times one minus the measured error divided by its ceiling. Timing units are ms and voltage units are mV.

## Native Harbor 0.28.0

| Agent | Reward | Verification seconds | Exceptions | Timeout / verification |
|---|---:|---:|---:|---:|
| oracle | 1.0 | 137.080547 | 0 | 4.377 |
| nop | 0.0 | 3.742832 | 0 | 160.31 |

Both native reward files matched the trial results. The 600 s budget exceeds four times 137.080547 s. All 65 error limits have at least 42.92% margin. The tightest is receiver R timing. The maximum R error has 74.26% margin and the minimum interval is 16.20% above its floor. The largest peak ratio departure from unity uses 29.98% of the permitted 0.16. The oracle has considerably more accuracy margin than the suggested 15–24% range.

The worker blocks sockets and all manual Docker runs used --network none. Harbor's installed TaskConfig.model_validate_toml on the supplied task.toml resolves environment.network_mode to PUBLIC. There is no explicit offline setting in the public task. Role A should set `network_mode = "no-network"` under `[environment]` (Harbor 0.28.0 equivalent of the legacy `allow_internet = false`) and refresh the handoff hash. I preserved the public files.

## Results
| Submission | Passed | Failed | Record gates passed | Complete regimes passed | Reward |
|---|---:|---:|---:|---:|---:|
| oracle | 174 | 0 | 108 / 108 | 12 | 1.0 |
| unclipped | 174 | 0 | 108 / 108 | 12 | 1.0 |
| strong | 101 | 73 | 90 / 108 | 0 | 0.0 |
| archived | 57 | 117 | 51 / 108 | 0 | 0.0 |
| static | 1 | 173 | 0 / 108 | 0 | 0.0 |
| standalone-bypass | 1 | 1 | 0 / 0 | 0 | 0.0 |
| nop | 1 | 1 | 0 / 0 | 0 | 0.0 |

Early exceptions terminate evaluation after the source and execution checks. Each complete run has 1 source, 108 record, 60 regime and 5 pooled checks.

| Regime | Axis | Oracle | Unclipped | Strong | Archived | Ceiling | Oracle margin |
|---|---|---:|---:|---:|---:|---:|---:|
| fractional | R | 0.8293241768723446 | 0.6880708379215266 | 4.03541097201755 | 5.788742442432094 | 2.17 | 61.78% |
| fractional | RR | 0.864405259263699 | 0.9304410212882063 | 2.041178449443988 | 2.613192801996329 | 2.7 | 67.98% |
| fractional | T | 0.9732192299862691 | 0.7834029780197944 | 4.5590474104233785 | 6.5550878830379 | 2.52 | 61.38% |
| fractional | ECG | 0.01145015577998355 | 0.010681968787295097 | 0.056862872409877564 | 0.07758244965363291 | 0.0349 | 67.19% |
| fractional | cycle | 0.0024039167101461583 | 0.0022632570292945033 | 0.012115529924657052 | 0.016970980453461997 | 0.00645 | 62.73% |
| rapid | R | 0.8837937950754529 | 0.7084684909614687 | 3.69644039454815 | 5.376792583417246 | 2.17 | 59.27% |
| rapid | RR | 0.8355197867611259 | 0.9688846314868466 | 1.963445464407965 | 2.6477814251274467 | 2.7 | 69.05% |
| rapid | T | 0.9984652262045104 | 0.8336735066619014 | 4.083509520384282 | 5.890501945646012 | 2.52 | 60.38% |
| rapid | ECG | 0.016572150398268346 | 0.015415597854687426 | 0.07093507641303894 | 0.09522329938847938 | 0.0349 | 52.52% |
| rapid | cycle | 0.0025157003770106432 | 0.0023383555803365664 | 0.011395694840062523 | 0.015893314851222543 | 0.00645 | 61.00% |
| long | R | 0.8509338712184464 | 0.7042646291824014 | 3.8082773911073553 | 5.229610679692657 | 2.17 | 60.79% |
| long | RR | 0.8783513602539684 | 1.0054333551600498 | 1.7849036205937305 | 2.5005938164302464 | 2.7 | 67.47% |
| long | T | 1.0809748930944276 | 0.8437149011720156 | 4.586737864676848 | 6.2468205384044495 | 2.52 | 57.10% |
| long | ECG | 0.008735084991082323 | 0.007832411815153153 | 0.03919965108055919 | 0.053179668168441864 | 0.0349 | 74.97% |
| long | cycle | 0.00250744119923933 | 0.002287885705858743 | 0.01112932876406294 | 0.015383718282047971 | 0.00645 | 61.12% |
| alternans | R | 0.8969062258046291 | 0.665408449586265 | 3.2434806126361986 | 4.949877423915678 | 2.17 | 58.67% |
| alternans | RR | 0.8856938283971328 | 0.9734531261576493 | 5.363933793241296 | 8.323643864203742 | 2.7 | 67.20% |
| alternans | T | 1.109112640946018 | 0.7971916181137351 | 3.8227601366727537 | 5.732156871531817 | 2.52 | 55.99% |
| alternans | ECG | 0.012550739268690924 | 0.010537312416648618 | 0.047804329248524194 | 0.06903711682865593 | 0.0349 | 64.04% |
| alternans | cycle | 0.002631180481195221 | 0.0022046978814753374 | 0.010061898513475387 | 0.014835225184112764 | 0.00645 | 59.21% |
| gain | R | 0.9632124931636733 | 0.843630657815837 | 3.3631519768103804 | 4.781421745160928 | 2.17 | 55.61% |
| gain | RR | 1.0363739729205608 | 1.2521349423624 | 3.22473428456759 | 4.162936378978756 | 2.7 | 61.62% |
| gain | T | 1.170986137686831 | 1.0768023392880435 | 3.960220075361093 | 5.379159812669399 | 2.52 | 53.53% |
| gain | ECG | 0.013232556220306712 | 0.014415436146989927 | 0.04987011863728957 | 0.06688586138353757 | 0.0349 | 62.08% |
| gain | cycle | 0.002796143747895228 | 0.002987269003173786 | 0.010732813623049097 | 0.014750438160876341 | 0.00645 | 56.65% |
| turn | R | 0.9721854223700972 | 0.8225612799943478 | 4.50317891157074 | 6.986044784879683 | 2.17 | 55.20% |
| turn | RR | 1.05335794520603 | 1.1858865536100835 | 2.1703217791955276 | 2.977479004944443 | 2.7 | 60.99% |
| turn | T | 1.1884702251218708 | 0.9935370941520935 | 5.2146754212121005 | 8.098582016276161 | 2.52 | 52.84% |
| turn | ECG | 0.013977099341081399 | 0.012531984549011803 | 0.06399559960178101 | 0.09216128971007237 | 0.0349 | 59.95% |
| turn | cycle | 0.0028786512886396095 | 0.0025529774099789858 | 0.013675372177044818 | 0.020626667943362306 | 0.00645 | 55.37% |
| receiver | R | 1.2386144810621662 | 0.6717680724486379 | 5.224288217572282 | 6.767605354783415 | 2.17 | 42.92% |
| receiver | RR | 0.7742497338262594 | 0.9054401885332067 | 2.38011000764883 | 3.0571687940796752 | 2.7 | 71.32% |
| receiver | T | 1.3974570205082426 | 0.7826095738924933 | 6.023828517625882 | 7.813729069100033 | 2.52 | 44.55% |
| receiver | ECG | 0.016666797570099052 | 0.010786948956590929 | 0.07169876126356649 | 0.08920834542997086 | 0.0349 | 52.24% |
| receiver | cycle | 0.0035093384650679332 | 0.0022166492704208327 | 0.015516135681467116 | 0.01997489261388696 | 0.00645 | 45.59% |
| motion | R | 0.9930051082956037 | 0.7426386449809497 | 3.24227274616917 | 4.721975183688461 | 2.17 | 54.24% |
| motion | RR | 0.8606363364272265 | 1.0263449743555488 | 1.607628226020064 | 2.2642754631924134 | 2.7 | 68.12% |
| motion | T | 1.2233035672475405 | 0.9115086745541432 | 3.66521566361691 | 5.269366021375045 | 2.52 | 51.46% |
| motion | ECG | 0.013879259200639612 | 0.011581351894318996 | 0.04461757290548515 | 0.06291893711618535 | 0.0349 | 60.23% |
| motion | cycle | 0.002881085528682579 | 0.0023927381597191877 | 0.009442480833212533 | 0.013450493894990456 | 0.00645 | 55.33% |
| bursts | R | 0.8847165452969706 | 0.9245884896248069 | 4.14479835221054 | 5.832912326973526 | 2.17 | 59.23% |
| bursts | RR | 0.9189790249057016 | 1.242570298010956 | 2.036972164687727 | 2.621164656614468 | 2.7 | 65.96% |
| bursts | T | 1.0778370088370655 | 1.1595190580082644 | 4.694445051787627 | 6.572383653031541 | 2.52 | 57.23% |
| bursts | ECG | 0.01253228370055315 | 0.01527338291757153 | 0.06027482072100512 | 0.0804566701864753 | 0.0349 | 64.09% |
| bursts | cycle | 0.002589042669685365 | 0.003104505679711368 | 0.012560863662262682 | 0.01728637018557233 | 0.00645 | 59.86% |
| echo | R | 0.8693933839097229 | 1.0533425004721026 | 3.6415889939330333 | 5.203739983175968 | 2.17 | 59.94% |
| echo | RR | 0.9110508351788525 | 1.6258594116168537 | 2.2186068470341387 | 2.805867731847911 | 2.7 | 66.26% |
| echo | T | 1.0613218635813935 | 1.275639504126784 | 4.172478292012766 | 5.750072515056281 | 2.52 | 57.88% |
| echo | ECG | 0.012723772542748825 | 0.01666812941397173 | 0.05012515393914177 | 0.06835829085509329 | 0.0349 | 63.54% |
| echo | cycle | 0.0026461621598068835 | 0.003466979346351591 | 0.010753111441667044 | 0.014939265389316484 | 0.00645 | 58.97% |
| respiration | R | 0.9553771460671615 | 0.7238839305968111 | 3.5761698177689305 | 4.758930284442632 | 2.17 | 55.97% |
| respiration | RR | 0.9820077689737694 | 1.0376948885581385 | 2.225257937942465 | 3.2747769636564095 | 2.7 | 63.63% |
| respiration | T | 1.1838021675750103 | 0.8947667661812976 | 4.056071800029762 | 5.3285418332482335 | 2.52 | 53.02% |
| respiration | ECG | 0.013750971815273995 | 0.011173795827158668 | 0.05041574218118547 | 0.0660011473214468 | 0.0349 | 60.60% |
| respiration | cycle | 0.002864520425693422 | 0.0023401847695066736 | 0.010693888614463916 | 0.014288672842878554 | 0.00645 | 55.59% |
| combined | R | 0.947697982262719 | 1.1015884088830528 | 4.848808390127449 | 7.220234547620452 | 2.17 | 56.33% |
| combined | RR | 1.0074438065809992 | 1.4367424616067643 | 2.205114600937562 | 3.339251877411204 | 2.7 | 62.69% |
| combined | T | 1.0888049849740595 | 1.3400039846420906 | 5.403309070140118 | 7.824454792562258 | 2.52 | 56.79% |
| combined | ECG | 0.01336458168920872 | 0.017791268880036865 | 0.06717021752945723 | 0.09473226296643825 | 0.0349 | 61.71% |
| combined | cycle | 0.002734827027447032 | 0.003647941118694883 | 0.014403006071676133 | 0.020916097761287934 | 0.00645 | 57.60% |
| pooled | R | 0.9404300526165822 | 0.8041845327056839 | 3.9439888980393145 | 5.634823945015227 | 1.8 | 47.75% |
| pooled | RR | 0.9173391382246108 | 1.1325738210622254 | 2.4351839313100747 | 3.382344398206921 | 2.32 | 60.46% |
| pooled | T | 1.12947958048027 | 0.9743641665677216 | 4.520191568661959 | 6.371738079328265 | 2.18 | 48.19% |
| pooled | ECG | 0.013286287709828046 | 0.012890799121619565 | 0.056080826327575994 | 0.07631211158403584 | 0.025 | 46.85% |
| pooled | cycle | 0.0027465008400424495 | 0.0026502867462102043 | 0.011873343678925103 | 0.016609678130251382 | 0.0054 | 49.14% |

| Submission | Max R error (ms) | Min interval (ms) | Min ratio | Max ratio | Peak worker KiB |
|---|---:|---:|---:|---:|---:|
| oracle | 4.1180523376607425 | 522.9134468138909 | 0.9668441297400965 | 1.0479701480495105 | 464056 |
| unclipped | 10.117529154128988 | 520.6781651406413 | 0.9125038139083991 | 1.1150191010685377 | 397308 |
| strong | 19.207795899607163 | 517.8881818596551 | 0.8053512807821765 | 1.1887989193791233 | 397168 |
| archived | 26.293384187803497 | 516.9722291643211 | 0.7575632958287816 | 1.319519329453191 | 397388 |
| static | 832.723083681534 | 570.322580645161 | 0.7792324166019275 | 1.3512919888896302 | 315956 |
| Limits | 16 | 450 | 0.84 | 1.16 | 3145728 |
