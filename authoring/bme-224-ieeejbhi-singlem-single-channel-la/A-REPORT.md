# Round 1 verification · Role A

**Ready for independent verification.** The reference passed all 26 checks twice per seed pair. Across both 384-record cohorts, the 84 continuous comparisons have 15.94–23.16% headroom. The slowest complete verifier run left 6.52× runtime margin. All five controls scored 0.0.

## What changed

An unmarked digital offset can affect multiple runs of samples after the analog signal has been conditioned and digitized. Run prevalence and duration change across six acquisition regimes. Each pairs two underlying EEG sources. All twelve original source classes remain. The parent retains pre-fault signals and passes only the observed quality traces to the candidate. A blink or an epileptiform spike can be genuine. Incorrect repair decisions affect the same decoded waveform used for both clients, all physical residuals and the contextual features.

The hard 164-slot packet and decoded ±100 µV bound remain. A new per-call allowance of 448 model views per input row limits receiver probing, with backward passes uncharged. The two new axes penalize slow-band error and the highest residual energy over every sliding 250 ms window. The verifier checks W, H, L, T, R0 and R48 independently at the pooled and recording-regime levels. Each pooled ceiling is stricter than the RMS of the corresponding six ceilings. Passing a pooled check cannot cover a failing stratum.

The model and adapter prefixes, numeric weights, two-offset receiver, decoder and one-tone smoke input are unchanged. The repository at 6db5b5af95f12b6180ffa762723a71ef06c92a4b differs from the shipped model through line 322 only in a docstring. A strict re-export reproduced all 219 entries (3,271,729 floats). See PROVENANCE.md and results/r1/smoke.log. The fault model and telemetry constraints are synthetic engineering extensions. The task makes no clinical or causal inference claim.

## Mechanical replay and controls

The original trial retained a rollout without a workspace snapshot. recover.py reconstructs both files in a-controls/r0_winner from logged listings and final edits. It checks both file sizes and the independent adapter excerpt. No original source digest was available. replay-check.py confirms all 52 archived quality numbers exactly at reported precision, with 33/33 checks and reward 1.0 on the archived task. The very same files run unmodified on the new interface and fail all six regimes even disregarding the budget. See results/r1/replay-check.log, replay.json and r0_winner.json.

| Run | Reward | Checks | Missed regimes | W | H | L | T | R0 | R48 | Views |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dev | 1.0 | 26/26 | 0 | 0.59463 | 1.15648 | 0.09519 | 1.56673 | 0.09252 | 0.09180 | 158976 |
| r0_winner | 0.0 | 13/26 | 6 | 4.35830 | 1.81907 | 4.07091 | 12.70037 | 225.00033 | 221.56049 | 2137800 |
| strong_competent_baseline | 0.0 | 19/26 | 6 | 0.71469 | 1.21862 | 0.13673 | 1.65215 | 0.14994 | 0.14736 | 158208 |
| decoupled_or_static | 0.0 | 19/26 | 6 | 0.44759 | 1.08619 | 0.11672 | 1.45237 | 0.03845 | 6.61524 | 158976 |
| standalone_bypass | 0.0 | 14/26 | 6 | 0.00071 | 0.93050 | 0.35833 | 1.33223 | 19.87074 | 19.89222 | 0 |
| nop | 0.0 | 6/17 | — | — | — | — | — | — | — | — |

* The strong baseline receives the initial fault estimator, protects 95 low modes, selects the strongest 69 remaining amplitudes per trace and fits a nonlinear joint objective with both physical bands, local energy, waveform and both feature losses by 205 batched BFGS steps. It meets interface, wire, hooks and resource checks. Its fixed support limits its ability to trade low-band fidelity against both clients.
* The decoupled control uses the reference support search and physical losses while optimizing neural fidelity for client zero alone.
* The bypass gets the same fault estimator and minimizes real-valued waveform error by magnitude truncation before quantizing. It implements the probe but omits the receiver during transmission.
* The unedited starter stops at its unimplemented receiver. Missing metrics are shown as dashes. No other control needs an exception to fail.

## Reference and validation

The reference scores possible offset intervals by their effect on stop-band residual energy, then searches spectral supports using the joint contextual Jacobian and compensated elimination. A nonlinear refinement balances both feature grids, slow and fast content, total error and a smooth local concentration penalty. The actual judge takes a hard maximum over all valid windows. The final quantized packet is decoded in float64. If necessary the amplitudes are scaled with a rounding allowance of √164/256 µV, which follows from orthonormal synthesis. The edge probe peak was 99.948085 µV.

### Calibration history

The initial 192-row developer run used 11357611. The initial independent run on 857909727595699 passed but four margins were outside the target range. On 1081528029614127 two margins fell outside the requested band despite a pass. A third trial with 365564680986871 passed but reached 29.27% sleep low-band margin. All three are calibration runs. To reduce sampling variation each verification now includes two independent 192-row batches. The development pair uses 11357611 and 365564680986871.

A first enlarged validation pair (555529962535326, 954326949124798) exposed one misidentified offset and failed. The 56 Hz estimator confused two samples of +32 µV with four samples of −16 µV. Moving the stop-band filter cutoff to 55 Hz used more transition-band information. All other solution logic, the verifier and thresholds remained fixed. The repaired estimator recovered every offset on the failed pair to within 0.000004 µV of the original signal. See results/r1/repaircheck.log. The 56 Hz estimator used by the controls and the 55 Hz estimator produced identical estimates on the entire development set. An estimator-only sweep over seeds 0 to 149 found one unresolved row in 28,800 at 55 Hz, on seed 71 (repeated as a diagnostic in sweep2.log). Thus successful verification on these cohorts does not imply error-free decoding for arbitrary seeds.

Following the repair, the pair 39386092536262 and 687884106398158 passed but had a 14.35% minimum margin. The reference now applies additional curvature to its slow-band penalty so that large residuals carry greater marginal cost. The ceilings and verifier were unchanged. The new independent pair (493770199189634,774042346164489) was drawn after this change.

### Frozen runs

Each stratum has 64 rows. The edge batch also serves as the permutation probe, keeping the small-call overhead down. The maximum 86,016 views applies separately to each quality batch. The table sums the views over both. The private copies change only the pair of quality seeds. The seven-row VJP and wire probes remain fixed between development and validation. The input order is shuffled. No cohort identifiers or fault labels enter the solution.

| Run | Reward | Wall s | 600 s / wall | RSS MiB | GPU MiB | Margins |
|---|---:|---:|---:|---:|---:|---:|
| dev | 1.0 | 92 | 6.52× | 2321.27 | 840.0 | 17.09–22.78% |
| dev-repeat | 1.0 | 74 | 8.11× | 2320.98 | 840.0 | 17.09–22.78% |
| fresh | 1.0 | 73 | 8.22× | 2320.77 | 840.0 | 15.94–23.16% |
| fresh-repeat | 1.0 | 68 | 8.82× | 2306.9 | 840.0 | 15.94–23.16% |

Complete shell wall time includes grader startup and the candidate process. The first run of each final cohort uses the suffix -repeat in the logs. Both runs of each cohort produced identical SHA-256 values for all 384 shuffled int16 packets and identical reported quality. Continuous margins are 100 × (1 − metric / ceiling) computed before display rounding. Resource and exact interface checks are separate.

* Dev packet digest `916b978353d0aa875410b00d416cbf60f6634acc9ec98ff712dfbad329143cd6`
* Fresh packet digest `9857b9c447cb0d9314776b03c761c026fd39ce8dc9810f0e05ce5f8cb6e7e42d`

### Developer cohort

| Scope | W | H | L | T | R0 | R48 |
|---|---:|---:|---:|---:|---:|---:|
| pooled_384_metrics | 0.594629 (18.66%) | 1.156477 (18.84%) | 0.095187 (18.64%) | 1.566733 (18.40%) | 0.092518 (18.84%) | 0.091802 (19.47%) |
| R1_rhythms | 0.586013 (19.28%) | 1.152219 (19.43%) | 0.097178 (19.02%) | 1.561312 (18.68%) | 0.092735 (19.36%) | 0.091974 (18.61%) |
| R2_sleep | 0.525072 (22.78%) | 1.123345 (19.76%) | 0.085678 (20.67%) | 1.514677 (20.28%) | 0.085824 (21.26%) | 0.084325 (22.64%) |
| R3_fast_activity | 0.629427 (20.33%) | 1.173089 (20.20%) | 0.102810 (17.09%) | 1.585085 (19.54%) | 0.095125 (21.38%) | 0.093972 (21.69%) |
| R4_evoked_and_spikes | 0.564440 (19.37%) | 1.141419 (20.18%) | 0.089898 (17.52%) | 1.531418 (20.24%) | 0.087830 (20.15%) | 0.087636 (20.33%) |
| R5_switch_and_blink | 0.611570 (21.29%) | 1.165158 (20.19%) | 0.099005 (18.85%) | 1.578701 (20.27%) | 0.095887 (20.75%) | 0.094381 (20.69%) |
| R6_muscle_and_contact | 0.643120 (21.09%) | 1.182602 (20.09%) | 0.095530 (21.70%) | 1.626632 (19.47%) | 0.097132 (20.38%) | 0.097862 (21.08%) |

### Fresh cohort

| Scope | W | H | L | T | R0 | R48 |
|---|---:|---:|---:|---:|---:|---:|
| pooled_384_metrics | 0.601015 (17.78%) | 1.159943 (18.60%) | 0.094875 (18.91%) | 1.573264 (18.06%) | 0.093431 (18.04%) | 0.092869 (18.54%) |
| R1_rhythms | 0.586590 (19.20%) | 1.152901 (19.38%) | 0.094741 (21.05%) | 1.551117 (19.21%) | 0.092412 (19.64%) | 0.092984 (17.71%) |
| R2_sleep | 0.540516 (20.51%) | 1.130812 (19.23%) | 0.085759 (20.59%) | 1.509183 (20.57%) | 0.086429 (20.71%) | 0.084848 (22.16%) |
| R3_fast_activity | 0.644508 (18.42%) | 1.181599 (19.62%) | 0.102235 (17.55%) | 1.598013 (18.88%) | 0.095466 (21.10%) | 0.093772 (21.86%) |
| R4_evoked_and_spikes | 0.564240 (19.39%) | 1.142000 (20.14%) | 0.091539 (16.02%) | 1.545210 (19.52%) | 0.091927 (16.43%) | 0.092468 (15.94%) |
| R5_switch_and_blink | 0.610798 (21.39%) | 1.164788 (20.22%) | 0.094632 (22.43%) | 1.580507 (20.18%) | 0.093840 (22.45%) | 0.091436 (23.16%) |
| R6_muscle_and_contact | 0.651333 (20.08%) | 1.186513 (19.83%) | 0.099448 (18.48%) | 1.651679 (18.23%) | 0.099979 (18.05%) | 0.100989 (18.56%) |

## Reproduction and handoff

Build environment/ using the exact tag in run-r1.sh. From the private directory run `./run-r1.sh oracle dev` and `./run-r1.sh oracle fresh $(cat fresh-r1.seed)`, repeating with labels dev-repeat and fresh-repeat. For each control use its name as both arguments. Run `./run-r1.sh smoke smoke` for the export and interface test. The harness uses isolated disposable network-disabled ARM64 GPU containers, a four-GiB cgroup, two CPUs, all four two-thread environment limits, a timeout and an exit trap. Each graded run under results/r1 includes the grader JSON, reward and timing log. The final file manifest is results/r1/frozen.sha256. Earlier calibration evidence is in prelim, prelim2, prelim3, estimator56 and linear under results/r1. Use `python3 -B report-r1.py` to check these final results and regenerate the handoff. The archive replay used the original image contents before updating the public contract. Earlier B and C reports concern Round 0. The new grader extends those earlier checks and awaits independent Role B review. The public manifest and anonymity audit are in PUBLIC-HANDOFF.md.
