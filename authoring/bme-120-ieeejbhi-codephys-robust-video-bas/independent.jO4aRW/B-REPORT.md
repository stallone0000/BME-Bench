# Independent verification requires oracle repair

The native oracle failed the optical map limits. Keep the fixtures and thresholds fixed. The strong control recovered the map accurately but failed two temporal requirements.

## Public checks and independence

All nine handoff hashes matched. Text review and byte scans including calibration found no provenance or local identifiers. The authorized arm64 neuro-signal base retains root. The contract specifies offline inputs, absolute density, signed timing, FFT bins, tie handling and aggregation. The spatial convolution, hard codebook lookup and decoder form a real fixed measurement pipeline. The earlier tests were moved unread to blind.Kg5tw6/previous. The nine hashes in blind-freeze.sha256 were recorded before solution access and rechecked after grading.

## Native Harbor 0.28.0

| Agent | Trial | Reward | Verifier seconds | Worker seconds | Exceptions |
|---|---|---:|---:|---:|---:|
| oracle | bme-120-ieeejbhi-codephys-robust__2PeQGSW | 0.0 | 12.9816 | 7.6692438600584865 | 0 |
| nop | bme-120-ieeejbhi-codephys-robust__gBTyrAg | 0.0 | 11.11956 | 3.146199196111411 | 0 |

The 600 s budget exceeds four times the oracle verification duration of 12.981600 s. The inference limit is 500 s. The worker runs without privileges on CPU, with a 3 GiB sampled aggregate RSS guard. Sampling may miss short spikes and can count shared pages twice. Manual Docker controls also use a 3 GiB cgroup limit. The task has no GPU allocation.

## Workloads and scoring

Each family contains three equally weighted independent clips. The generator uses varying cardiac phase, harmonics and amplitude, quadratic illumination, per-site reflected color and drift, achromatic interference, persistence through missing frames, contiguous glare, shot noise and 12-bit quantization. The clean codec screens intrinsic distortion before camera simulation. Stressors vary by profile below. The grader uses only in-contract acquisitions. It rejects malformed arrays, nonfinite values, invalid amplitudes, degenerate decoded signals and premature exits.

The parent compares protected bytes with frozen copies, sends one clip at a time and recomputes the map and both decoded signals from pristine modules. The worker invokes both required methods. Temporary files are removed on exit. Counts reflect 36 clips, with all three marked failed for a failed family mean. The separate pooled gate is mandatory.

| Run | Passed | Failed | Failed regime means | Peak violations by clip | Reward |
|---|---:|---:|---:|---:|---:|
| native oracle | 33 | 3 | 1 | 2 | 0.0 |
| nop | 0 | 36 | unscored | unscored | 0.0 |
| standalone | 0 | 36 | unscored | unscored | 0.0 |
| static | 0 | 36 | 12 | 36 | 0.0 |
| strong | 33 | 3 | 1 | 0 | 0.0 |
| hybrid | 36 | 0 | 0 | 0 | 1.0 |

The starter and compiled standalone estimator fail at the missing methods. Static uses a fixed gain and a band-limited chromatic median. Strong alternates robust field regression with tile-specific cosine drift, color and gain regression, interpolates gaps, inverts persistence and smooths the pulse. Its pooled rate and slow-regime code errors both fail. Hybrid is a private post-freeze feasibility check using strong logits and oracle traces and estimation. It is excluded from the four wrong controls. The preceding archived B decision was a repair request. No numbered winning strategy was identified.

## Numerical comparison

Headroom is 100 × (ceiling − error) / ceiling. Regime rows use each method's worst three-clip mean. Peak rows use maxima over all clips. All decisions use unrounded values.

| Scope | Metric | Oracle | Strong | Hybrid | Ceiling | Oracle margin |
|---|---|---:|---:|---:|---:|---:|
| pool | wave | 0.09437471520458499 | 0.1096144404433662 | 0.09412671911316699 | 0.13 | 27.404% |
| pool | slope | 0.18275479033472497 | 0.19632005279162204 | 0.18278764586572271 | 0.263 | 30.511% |
| pool | rate | 0.10079365079365082 | 0.15119047619047618 | 0.10039682539682543 | 0.1445 | 30.247% |
| pool | codes | 0.13533708890932897 | 0.16727034813021524 | 0.1341972570934488 | 0.17 | 20.390% |
| pool | map | 0.15836052629582362 | 0.03804867734469409 | 0.03804867734469409 | 0.0945 | -67.577% |
| regime | wave | 0.10257223954898627 | 0.14162570945756062 | 0.10257224337262079 | 0.19 | 46.015% |
| regime | slope | 0.198082218578694 | 0.2312898725829066 | 0.1980822064747697 | 0.49 | 59.575% |
| regime | rate | 0.16666666666666666 | 0.20476190476190478 | 0.1619047619047619 | 0.33 | 49.495% |
| regime | codes | 0.151971554602799 | 0.20968061624980613 | 0.1493379574928829 | 0.2 | 24.014% |
| regime | map | 0.8604481871870794 | 0.06886650346859581 | 0.06886650346859581 | 0.3 | -186.816% |
| peak | peak_rate | 0.4 | 0.9 | 0.4 | 0.9 | 55.556% |
| peak | amplitude | 1.9086878037039354 | 1.9412969108318603 | 1.9086877981263204 | 2.45 | 22.094% |
| peak | step | 1.511102636988866 | 1.4463480678500102 | 1.5111026351653378 | 2 | 24.445% |
| peak | peak_map | 3.657176816898623 | 0.47541255168406593 | 0.47541255168406593 | 1.3 | -181.321% |

| Regime | Oracle map | Strong map | Oracle codes | Strong codes |
|---|---:|---:|---:|---:|
| slow | 0.06307363661879835 | 0.058172597177281904 | 0.12335987361298695 | 0.20968061624980613 |
| fast | 0.04935954881859767 | 0.03050715013056135 | 0.1432702018762352 | 0.16244426882793647 |
| acceleration | 0.09534269068604644 | 0.02998031469150675 | 0.13496157142095971 | 0.17285209739619933 |
| light | 0.8604481871870794 | 0.026457090039032183 | 0.151971554602799 | 0.1678431791976066 |
| memory | 0.08670595648141564 | 0.03980372950775357 | 0.1493379574928829 | 0.17092700220074394 |
| color | 0.15939883858434906 | 0.06886650346859581 | 0.1301416288218931 | 0.14833906519768938 |
| glare | 0.061604891372865976 | 0.03216552416170982 | 0.13174550394603535 | 0.15505162472839384 |
| dropout | 0.04668869853852681 | 0.02722573462202761 | 0.13087568095489185 | 0.16325816221114695 |
| weak | 0.08824373584185308 | 0.03605664294874541 | 0.12344494938034963 | 0.17145375758540693 |
| drift | 0.09355172823476249 | 0.03814512412396697 | 0.14718032965940306 | 0.15925995896867948 |
| references | 0.1259902187200212 | 0.038547519403914814 | 0.12507998525178013 | 0.16874667361130732 |
| combined | 0.16991818446556808 | 0.030656197861232845 | 0.13267582989173085 | 0.15738777138766666 |

## Counterexample and replay

From the task root run `(cd tests && sha256sum -c ../../../authoring/bme-120-ieeejbhi-codephys-robust-video-bas/blind-freeze.sha256)`. Run native Harbor with the task path and oracle and nop agents. In b-controls run `bash run.sh nop standalone static strong` followed by `bash hybrid.sh`. The diagnostic.py script runs inside the same image with tests and solution mounted at their absolute container paths. Its log lists the worst tile of each light clip.

Use phantom.make with kind light and indices 1 and 2, seeds 593734 and 593735. The 16-unit quadratic coefficients vary independently. The oracle predicts 7.681883811950684 at (7, 0) against 4.02470699505206 and 2.6320306062698364 at (7, 7) against 3.962889263920631. Both exceed the 1.30 absolute error bound. The pooled map also remains above the 15% margin target of 0.080325 even if the light family is omitted. Review shrinkage of quadratic terms and attenuation of large smooth spatial changes by the outlier weights. Compare with strong.py's lightly regularized reference fit before recalibrating the temporal path. Preserve the original task solution for baseline comparisons.
