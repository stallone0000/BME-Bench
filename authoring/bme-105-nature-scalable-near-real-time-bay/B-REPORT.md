# Blind review of progressive posterior display

**Disposition — needs_a_repair.** Weighted k-medoids with bounded quadratic weight fitting scored 1.0 on all 13 mandatory checks. The independently generated suite does not discriminate reliably. Each case has only three or four distinct dated tree and marker histories, fewer than the first cache can hold. Within each history the revised log sizes vary by a common offset. This makes the posterior easy to represent with medoids. The public ranges allow this structure. These results establish a problem with the frozen suite and do not establish that every valid ensemble is easy. Recalibration should include more independent topology, visibility, path and demographic changes while checking feasibility at the first cache size.

## Independence and integration

All 17 public hashes matched. No identifying paper, account, host, internal path or mirror references were found. The institutional license was preserved. The authorized compbio-gpu ARM64 base ran as UID 0. The task specifies CPU execution with no GPU. The driver uses the real tree traversal, demographic integrals and generic event sweep. The prior tests were moved unread to blind-review/original. The five files in blind-review/freeze were hashed before solution inspection and retained through the runs.

The verifier compiles fresh sources as an unprivileged user, checks the immutable driver, headers and engine hashes, and runs one process per ensemble. A preinitialization filter restricts file opening, subprocesses and networking. The process limits are 2 GiB address space, 32 MiB output, 100 s compilation and 30 s per case. No cached workspace results are read. Private negative tests caught a nonzero exit and a timeout and rejected extra output, bad weights, duplicate IDs, truncated rows and nonfinite values. Malformed input has no specified response, so only valid inputs are scored.

## Hidden cases

Two deterministic ensembles per family use seeds 387471 through 387482. Each family carries 2/13 of the check count and the pooled check carries 1/13. Reward requires every check. All cases include overlapping labels, tied marks, repeated probes, both population types, missing tips and equal source and target curves for the first draw.

| Family | Draws | Tips | Main stress |
|---|---:|---:|---|
| Serial |128|48|Staggered sampling, two knots, smallest cache|
| Bottleneck |154|64|Twelve alternating population knots|
| Censored |183|83|Missing marked clade and extensive tip dropout|
| Homoplasy |217|96|Recurrent switches including a 256-flip branch|
| Synchronous |224|108|Coincident mergers, simultaneous tips and full-tree group|
| Extrapolation |256|128|64 probes including both time bounds|

The independent reference builds descendant bit masks, assigns the first matching ancestor, propagates missingness and marker states, and integrates the visible count vector across knots, switches and probes. It computes the density ratio directly from merger rates and pair exposure using all branches. Scoring uses the reference posterior for all five feature means and variances. It checks probability bounds and conservation, finite values, shape, uniqueness and every prefix weight bound.

## Native Harbor 0.28.0

| Agent | Reward | Passed | Exceptions | Trial s | Verification s | Timeout multiple |
|---|---:|---:|---:|---:|---:|---:|
|oracle|1.0|13/13|0|48.476852|32.270425|18.59×|
|nop|0.0|0/13|0|24.278553|7.192593|83.42×|

## Private Docker controls

All controls ran offline with two CPUs and a 3 GiB cgroup cap. Sources, results and run scripts are under b-controls/blind. The deep1024 source matches the prior winning implementation byte for byte in the three editable modules. The strong exchange implementation reuses the existing 1,024-start control. The additional medoid implementation uses its feature construction, greedily minimizes posterior-weighted squared distance to the nearest selected history, refines unlocked slots, and fits each bounded simplex by pairwise coordinate descent.

| Control | Reward | Pass | Fail | Peak MiB | Failed ensemble indices |
|---|---:|---:|---:|---:|---|
|nop|0.0|0|13|145.29|0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11|
|bypass|0.0|0|13|145.45|0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11|
|static|0.0|0|13|146.04|0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11|
|archived|0.0|1|12|152.46|1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11|
|deep1024|0.0|1|12|153.42|1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11|
|strong|0.0|10|3|153.87|3, 8, 9|
|medoids|1.0|13|0|147.66|none|

The bypass supplies a separately compiled shape-compatible executable and saved output. The static control orders accurate draws by corrected weight. Biology failures prevent pooling. The archived and deep1024 controls use uniform display weights.

## Oracle headroom and passing control

Headroom is 100 × (1 − score / ceiling). Minimum headroom includes all twelve cases and the pooled check. Exact per-case comparisons follow.

| Axis | Oracle pooled | Medoids pooled | Pooled ceiling | Minimum oracle headroom |
|---|---:|---:|---:|---:|
|Lineage|1.8838858448334974e-08|3.13022972292848e-07|0.000499|99.993848%|
|Marker|9.591397598281525e-09|3.81060591341034e-07|0.001045|99.998180%|
|Dispersion|7.773367257618151e-07|3.705559073935526e-05|0.012637|99.980381%|
|Change|3.238368703792958e-09|2.5192014847562367e-07|0.000385|99.996831%|
|Covariance|1.0211291940334767e-07|4.4465326530582855e-05|0.014109|99.998754%|
|Log ratio (worst absolute error)|5.81969021584694e-12|5.81969021584694e-12|2e-08|99.970902%|
|Probability (worst absolute error)|1.5543122344752192e-15|1.5543122344752192e-15|2e-09|99.999922%|
|Mass (worst absolute error)|1.7763568394002505e-15|1.7763568394002505e-15|1e-10|99.998224%|

### Exact vectors in the five-axis table order

Each row gives the case index, oracle, medoids and ceiling.

```text
0 [4.336103427896847e-09, 6.220071048564996e-09, 6.507755019710458e-07, 1.3090285007622681e-09, 1.7494385519977006e-07] [3.4207289277771246e-07, 1.933982293756205e-06, 0.00014875171545678371, 2.1929504904795653e-06, 0.0005119591692464724] [0.000759, 0.000541, 0.017468, 0.000574, 0.014036]
1 [2.8040923632206646e-08, 3.006711666622805e-09, 1.4475199269159522e-07, 2.923693424497427e-09, 2.440343966280609e-08] [1.698874004875539e-08, 8.8506227343555e-08, 3.5246636297834796e-06, 1.5016705594546974e-08, 1.1819209926803904e-06] [0.000957, 0.002049, 0.021503, 0.001009, 0.020951]
2 [2.291868088840214e-09, 7.845074218185846e-09, 2.6132748948997994e-07, 7.063696973433389e-10, 3.175177503632129e-08] [4.4173276397578035e-09, 3.276058466918581e-08, 1.2607359591494983e-06, 1.66945387995558e-09, 8.791924867271011e-08] [0.000357, 0.00097, 0.009065, 0.000227, 0.013953]
3 [6.5383844508466596e-09, 1.0039717017591453e-08, 4.0280922444014165e-07, 4.373167132542062e-09, 3.687563050339218e-08] [1.9145430812510407e-09, 4.279701625253814e-08, 2.9637983285138074e-06, 6.510468017735237e-10, 1.3688106161612205e-07] [0.000473, 0.001058, 0.013263, 0.000138, 0.009677]
4 [6.02267580623492e-08, 3.487821995952817e-08, 5.027269116917465e-06, 3.3458402357151994e-09, 5.434425298785522e-07] [1.5563609913834542e-06, 5.883213107765954e-07, 0.00016195111384808655, 4.960578266595297e-07, 7.185252324318052e-06] [0.000979, 0.002028, 0.025625, 0.00105, 0.051694]
5 [1.659154516541103e-08, 7.390324378857359e-09, 2.081627045162706e-07, 4.016456437618647e-09, 1.231613214251196e-07] [1.2811917625805728e-08, 1.719640251224527e-08, 1.4068847868382127e-06, 2.711860668393502e-09, 4.549032522450503e-07] [0.000979, 0.002028, 0.025625, 0.00105, 0.051694]
6 [4.1683673370635356e-08, 9.846733973737161e-09, 4.053235218432281e-07, 6.726569238818771e-09, 8.870484782534918e-08] [7.71086807427094e-07, 5.72998247303525e-07, 1.6713053444701624e-05, 1.5732750442816395e-07, 4.942437735601333e-06] [0.000759, 0.000541, 0.017468, 0.000574, 0.014036]
7 [5.940622841034682e-09, 1.400278800213066e-08, 2.4295885361443386e-07, 4.4193844088114354e-09, 1.067905862528949e-07] [9.922870493720615e-08, 6.603234965727415e-07, 1.0859830553005356e-05, 3.569143398920333e-08, 3.6225092205274873e-06] [0.000957, 0.002049, 0.021503, 0.001009, 0.020951]
8 [2.7692061828108872e-09, 1.1091718387473965e-08, 1.6610375808695996e-07, 1.9846872540758515e-09, 3.7468906996655255e-08] [5.188323036732804e-09, 2.3571838988291122e-08, 1.2850876778996249e-06, 1.155245238497887e-09, 1.0836156111255326e-07] [0.000357, 0.00097, 0.009065, 0.000227, 0.013953]
9 [1.0469071263029396e-08, 2.2834716355388016e-09, 1.4131389156238296e-07, 1.9756728208253565e-09, 1.8376662713753737e-08] [1.5140106825180215e-08, 1.3681839677307967e-07, 8.19878239294802e-06, 3.9016431464428e-09, 1.353932175581789e-06] [0.000473, 0.001058, 0.013263, 0.000138, 0.009677]
10 [2.659866864219657e-08, 3.3050524079335664e-09, 1.2691872350868357e-06, 3.18678066625718e-09, 2.9553855984722555e-08] [8.800922114511091e-07, 4.391368521803232e-07, 7.330331525148612e-05, 1.0221411048875594e-07, 1.2417845214792576e-06] [0.000979, 0.002028, 0.025625, 0.00105, 0.051694]
11 [2.05794762527622e-08, 5.186888483213533e-09, 4.0805741892144174e-07, 3.892774628247953e-09, 9.881621360835066e-09] [5.09731012801163e-08, 3.631442896412403e-08, 1.4448107543067157e-05, 1.3694460332655517e-08, 1.3088470266871665e-06] [0.000979, 0.002028, 0.025625, 0.00105, 0.051694]
pooled [1.8838858448334974e-08, 9.591397598281525e-09, 7.773367257618151e-07, 3.238368703792958e-09, 1.0211291940334767e-07] [3.13022972292848e-07, 3.81060591341034e-07, 3.705559073935526e-05, 2.5192014847562367e-07, 4.4465326530582855e-05] [0.000499, 0.001045, 0.012637, 0.000385, 0.014109]
```

The additional oracle replay under a 3 GiB Docker cap had a cgroup peak of 146.31 MiB and identical scores on all checks.

