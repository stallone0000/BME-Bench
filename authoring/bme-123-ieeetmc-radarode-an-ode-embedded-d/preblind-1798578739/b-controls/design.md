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

