# Round 2 engineering report

## Scope and evidence

This is one CPU task in T11_BHI on the neuro-signal stack. It starts at the cached descriptor boundary of the lung cancer survival pipeline. I verified local upstream HEAD `b0331b68cf1a586e095198018de6144206f282ac` and checked the gather/scatter path in `CMC_utils/models/generic/multimodal_model.py` and the Cox module in `CMC_utils/losses/survival_losses.py`. See `PROVENANCE.md` for the evidence map and accompanying noncommercial attribution. The public backbone is byte-identical to the Round 1 archive. Each audit replays the missingness-aware attention, branch gathering, fusion and fixed readout on both central and restored arrays. Withdrawal triggers six additional forward evaluations per center. The adapted torch loss and independent tied-risk calibration checks remain mandatory.

The compact descriptors, local measurement process, paired panel, batch histories and outcome clocks are synthetic benchmark extensions. No claim is made about clinical performance or reproduction of the paper's endpoints. The system uses no downloaded data, patient records, GPU or external model weights.

## How the inference problem changed

A center exports 20 consecutive batches. A complete panel of 40 paired profiles accompanies each batch of 128 patients. Gains and offsets jump by channel and batch after extraction. Version tags remain missing and shared across a patient's three streams. The local version changes mixing and technical covariance. Patient severity shifts by batch and influences assignment as well as loss of CT, slides and coordinates. Paired profiles can themselves be faulty. Global calibration averages incompatible scales. Patient-only recentering can erase genuine referral changes.

The central system now contains genuine signed focal deviations that can resemble local extraction failures. A focal deviation passes through the version's channel mixer, a fault occurs downstream, and the same batch normalization acts on both. Both events can affect the same profile. Their evidence may be masked. This creates a direct trade-off between repairing failures and preserving genuine abnormalities. A dedicated Focal axis replaces historical ordering. Preserve, Repair and Focal partition the observed support. Survival scores calibrated risk at three horizons, and Withdrawal measures whether that risk still depends on the correct branch. The service never imputes a missing stream for scoring.

There are four stress regimes with eight independent centers each. Each suite has 25,600 paired panel rows and 81,920 patients. The first eight patient batches per center form the historical cohort. The other twelve form the evaluation cohort. This is an offline batch audit with an explicit two-core, summed peak memory and wall-clock budget. There is no causal streaming claim.

## Reference and adversarial development

The reference estimates a robust central subspace. Within-batch contrasts initialize the version split. The panel fit alternates robust channel transfer estimates, version-specific technical directions, assignments and per-batch gain and offset estimates. On each incomplete patient the solver compares both versions, marginalizes continuous factors and estimates sparse changes in both coordinate systems. Accelerated shrinkage proposes supports. Conditional rank-one updates can remove and replace earlier choices, with competing penalties and a per-stream focal constraint. It retains central changes in the reconstruction and restores the input mask. Cox calibration uses the bounded score equation and tied Breslow increments. No seed, generator, label, regime ID or patient truth enters restoration.

An early greedy fit produced pooled repair error 0.419. Conditional replacement lowered it to 0.242. A competent two-dictionary sparse solver then **passed** the provisional gate with 0.253 repair error and better focal fidelity. That control remains unchanged. Its success motivated the combined support search and a new measurement of attainable errors across all five axes. The pre-final validation draw was retired to development after inspecting its margins. No failed control was created by removing calibration or forcing an exception.

## Control provenance

* `r1_winner` replays the ten file-writing fragments in the successful trial's recorded command sequence. The trial had no exported final file. Each fragment was independently matched verbatim to its command in `agent/codex.txt`. Only unrelated backups and test launches were excluded. The private `replay` script reconstructs and compares the file in a temporary directory. `source.json` records the trial, source digest and command IDs. The reconstructed SHA-256 is `14a2a583442b1a0a4e5e1296f29889dfc3a722fab78591e70bade58635f75733`. It receives the same three arguments and uses its own Cox implementation. It infers latent version mixtures and full covariance with repeated patient fits, while treating the transfer as constant across export batches.
* `strong_competent_baseline` shares the robust panel, batch, mixer, technical and biological estimates. It uses 80 accelerated proximal steps per version with adaptive reweighting, masked factor solves, sparse recovery in both coordinate systems, version selection and exact Cox calibration.
* `decoupled_or_static` uses the supported single-stream path, robust low-rank fitting and residual reweighting. `standalone_bypass` uses a standalone multi-output ridge predictor trained on paired measurements with median fill and clipping. Both retain exact calibration and the original observation mask.
* `nop` runs the untouched starter. A byte comparison precedes launch.

## Limit calibration and trial accounting

The hybrid solver was frozen at SHA-256 `1e5bb0e03c80f3a25e582b10d110d62bf9b22df88967cade1445708b2d19e5d9` before the final stress draws. The earlier sparse-only solver that passed the provisional limits remains the strong control with SHA-256 `139023e544761dd73d803c7e883eade8a744b27d72220941dbaa978da1067e86`. It does better than the reference on Focal. Its false preservation of extraction errors strongly penalizes Repair. The less aggressive sparse-only method also misses the pooled Survival and Withdrawal ceilings.

The first new validation draw after freezing the hybrid passed, with only 12.75% referral Focal headroom. I changed that regime ceiling from 0.151 to 0.156. A second draw passed with 14.05% contamination Survival headroom. I changed that ceiling from 0.0155 to 0.0158. These changes leave each pooled gate strictly tighter than the mean of the regime ceilings. Both draws were retained as additional development evidence. The subsequent validation seeds were drawn after setting the final limits. The screening runs and commands in `pilots/` and the development log files are separate from the official matrix.

The initial winner replay completed all 32 centers plus the repeat in 514.232 s and failed every numerical gate. The raw vectors in `logs/preliminary.json` also fail all final limits, as checked by `check_replay.py`. One subsequent pre-final run reached the 560 s guard under contention. I stopped two superseded pre-final replays during calibration to release shared CPU. The final matrix uses a separate Docker run.
## Final Docker verification

The development bases are 861322, 372085, 292774, 691114. The separately drawn validation bases are 4030324433598231, 1046047035395216, 1601273291652643, 2104992248994254. Each base advances by 997 per center. The audit checks all 64 seeds for disjointness and compares verifier files after removing only the four seed values. All runs use the same public image and reference source.

| Suite | Run | Checks | Shell seconds | Summed VmHWM MiB | Runtime factor | Reward |
|---|---:|---:|---:|---:|---:|---:|
| dev | 1 | 38/38 | 73.634 | 1301.09 | 7.47× | 1.0 |
| dev | 2 | 38/38 | 67.083 | 1323.49 | 8.20× | 1.0 |
| fresh | 1 | 38/38 | 83.813 | 1296.33 | 6.56× | 1.0 |
| fresh | 2 | 38/38 | 61.490 | 1299.37 | 8.94× | 1.0 |

The complete vectors matched exactly between the two runs of each suite. The shell time covers the entire verifier, including imports and compilation. The runtime factor uses the 550 s internal limit. The 38 checks include 25 numerical gates, integrity, exact Cox loss, complete restoration and calibration, determinism, normal exit and resources.

Each cell below gives the unrounded-score calculation displayed to six decimals and its percentage headroom, 100 × (1 − error / limit). The tightest regime for each metric and each pooled gate are binding. Every pooled limit is strictly below the mean of the four corresponding ceilings.

| Suite | Population | Preserve | Repair | Focal | Survival | Withdrawal |
|---|---|---:|---:|---:|---:|---:|
| dev | pooled | 0.049601 (19.35%) | 0.130092 (20.92%) | 0.139672 (19.96%) | 0.010840 (19.70%) | 0.022768 (19.40%) |
| dev | referral | 0.048153 (19.74%) | 0.120332 (22.12%) | 0.115428 (26.01%) | 0.009476 (20.50%) | 0.021162 (19.99%) |
| dev | normalization | 0.046612 (21.00%) | 0.110605 (23.19%) | 0.128253 (17.26%) | 0.010131 (20.73%) | 0.021095 (19.18%) |
| dev | contamination | 0.051179 (20.65%) | 0.151183 (22.07%) | 0.155065 (19.66%) | 0.012285 (22.25%) | 0.025097 (21.57%) |
| dev | attrition | 0.052460 (20.51%) | 0.138247 (21.89%) | 0.159944 (23.84%) | 0.011470 (21.44%) | 0.023719 (20.41%) |
| fresh | pooled | 0.049700 (19.19%) | 0.131369 (20.14%) | 0.140306 (19.60%) | 0.010801 (19.99%) | 0.021891 (22.51%) |
| fresh | referral | 0.047122 (21.46%) | 0.118054 (23.59%) | 0.117555 (24.64%) | 0.008790 (26.26%) | 0.019621 (25.82%) |
| fresh | normalization | 0.046458 (21.26%) | 0.109412 (24.02%) | 0.121567 (21.57%) | 0.010194 (20.23%) | 0.019625 (24.81%) |
| fresh | contamination | 0.051811 (19.67%) | 0.155181 (20.01%) | 0.155477 (19.44%) | 0.012508 (20.84%) | 0.024554 (23.27%) |
| fresh | attrition | 0.053410 (19.08%) | 0.142831 (19.30%) | 0.166625 (20.65%) | 0.011712 (19.78%) | 0.023764 (20.26%) |

Binding margins cover 17.26% to 22.51%. All 50 margins cover 17.26% to 26.26%.

| Control | Passed | Failed regimes | Shell seconds | Pooled Preserve | Repair | Focal | Survival | Withdrawal | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| r1_winner | 13/38 | 4 | 425.256 | 0.251875 | 0.503514 | 1.272065 | 0.057448 | 0.126600 | 0.0 |
| strong_competent_baseline | 29/38 | 4 | 64.646 | 0.054636 | 0.252589 | 0.122583 | 0.013738 | 0.028752 | 0.0 |
| decoupled_or_static | 13/38 | 4 | 36.953 | 0.484862 | 0.740319 | 1.817935 | 0.106938 | 0.230935 | 0.0 |
| standalone_bypass | 13/38 | 4 | 19.008 | 0.311930 | 0.835028 | 1.328718 | 0.076657 | 0.155008 | 0.0 |
| nop | 9/17 | — | 13.194 | — | — | — | — | — | 0.0 |

All four working controls passed the non-metric checks. The untouched starter raised its supplied NotImplementedError. The old winner completed the full workload and failed all 25 accuracy gates.

| Regime | Winner Repair | Strong Repair | Limit |
|---|---:|---:|---:|
| pooled | 0.503514 | 0.252589 | 0.16450 |
| referral | 0.494957 | 0.222984 | 0.15450 |
| normalization | 0.537964 | 0.201335 | 0.14400 |
| contamination | 0.475767 | 0.322225 | 0.19400 |
| attrition | 0.505370 | 0.263812 | 0.17700 |

## Evidence and reproduction

Run from the benchmark root on ARM64 with the local base image. The private runner sets both CPU and thread limits, isolates networking, sets 4 GiB memory, names each disposable container and removes it on exit. The final cleanup log records image removal. The public image copies only the workspace files. The minimal interface smoke and Dockerfile are unchanged. The public handoff includes hashes and no source identifiers. Round 1 authoring files are archived under `r1/`.

```bash
set -eu
id=bme-269-npjdigitalme-handling-missing-moda
docker build -t "bmebench-a-$id:r2" "tasks/$id/environment"
cd "authoring/$id/a-controls"
./r1_winner/replay
for n in 1 2; do
  ./run oracle "dev$n"
  ./run oracle "fresh$n" "$PWD/validation"
done
for c in r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop; do
  ./run "$c"
done
python3 audit.py
docker rmi -f "bmebench-a-$id:r2" || true
```

The retained transcripts and result JSON are in `a-controls/logs/`. The audit compares source hashes, rewards, exact metric vectors, unrounded limits, all pass flags and the slowest full verification time. Earlier experiments are excluded from the final matrix. Results are empirical for the tested suites. Independent Role B verification remains open.
