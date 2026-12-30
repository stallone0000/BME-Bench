# Role A verification · Round 2

## Scope

One offline Linux ARM64 task couples native tree search, atlas reconstruction and serial estimation. The grounded components are mapped to the upstream pin in `PROVENANCE.md`. The starter retains the native tree, likelihood, matrix, NJ and NNI code plus the read-processing modules. The reference restores missing-aware distances, ancestral and ordinary rooted SPR, pruning and subtree rerooting. Its read likelihoods account for per-cell dropout and amplification, allelic skew and site artifacts. The inferred tree constrains both singlet calls and doublet decomposition. Native output substitution must change the final atlas topology. The single-cell and native stress cases and their objectives remain in force.

The serial assay is a synthetic extension. Its kinetics, fragment contributions and reagent budgets are benchmark conditions without clinical validation. Both lesions draw from the same true lineages. Only index influx and burden are scored. A persistent background founder can change independently and contributes through a separate washout recurrence. Both fractions are generated at every site, before indexing by the policy. Draw positions determine the mixture coefficients. Each marker has three aliquots per series across both fractions. A dropped measurement spends an aliquot. Any later request after depletion consumes a slot and returns zero. Thus the 96 slots across a series can use all 96 aliquots only with feasible allocation. The evaluator propagates the irreversible reported burden on every locus from the locked singlet matrix and one conserved simplex vector. Draws 9–12 have a separate burden ceiling to measure the consequences of earlier spending and reporting.

The reference uses conditional variance to choose a panel and allocates slots using remaining inventory, founder uncertainty and noise. For each retained history it integrates over both possible founders using the distinct mutation signatures on the chosen probes. Eight clades induce at most nine signatures by nesting or disjointness. This keeps joint likelihood evaluation bounded even on the large atlas. The monitor uses a robust binomial likelihood and stratified sampling of history and founder pairs. The alternative policy in the strong control propagates the full joint Markov distribution over founder pairs and substitutes posterior means for the three continuous states. It uses the known mixture coefficients, exact conditional binomial likelihood, renewal, background persistence, two fractions, inventory and noise-aware adaptive allocation. Both use the same native and atlas reference.

## Historical replay and validation

The winning attempt exported no workspace. `a-controls/r1_winner/recover.py` extracts its workspace edits in execution order from the recorded trajectory. The trajectory hash, installer, eight resulting source files and checksums are preserved with the original verifier result. The archive replay earned 1.0 on 39/39 cases. Every quality score and all 18 response transcript digests agreed with the original trial. The Round 2 run uses the identical installer and message interface. All structural gates and all six native and atlas measures still pass. The changed physical measurements and spending constraints produce the failures below.

The task manifest in `a-controls/logs/round2/freeze.sha256` was created before the fresh offsets in `seeds2.json`. Only these offsets differ in `validation2/`. Both suites retain 14 reference read cohorts and nine reference native matrices. Four additional atlas replicates and one heterogeneous native matrix use new seeds in validation. All design calibrations, trajectories and measurements are regenerated. Each suite scores 18 × 4 × 24 × 12 = 20,736 updates, plus a full replay on the clean atlas. These validation results apply to two finite suites sharing a regression bank. Independent review of the new physical model remains with Role B.

## Doublet regression

The first validation suite passed every serial limit in both runs but failed the mixture limits. One artifact-rich replicate had nine detected doublets out of ten. That suite became a calibration regression. Its seed map, verifier, pre-fix solution, manifest and logs are in `a-controls/calibration/r2a/`. A diagnostic using the starter search found the weakest positive repeatedly supported a pair, just below the original one-fit threshold. The reference now also accepts evidence for a doublet that persists through two successive atlas fits, with penalties for the number of possible parental pairs and overdispersion. No metric or threshold changed. The repaired implementation recovered all ten doublets and lowered the affected cohort’s mixture loss from 0.117505 to 0.049922 against 0.066. The complete regression suite passed 39/39 with margins from 16.72% to 22.74%. It is listed separately from the fresh validation evidence. The final seed offsets were drawn after freezing the repair. The five controls use exactly the same development verifier. The original winner, bypass and untouched starter ran independently of the reference. The two controls that use the reference atlas were rerun after the fix.

## Docker controls

Each row maps to `a-controls/logs/round2/<label>/` with the verifier record, text reward and run log. The case counts include the pooled serial limits and all four regime limits. The table reports pooled RMSE.

| Label | Reward | Cases passed | Influx | Burden | Late burden | Failed regimes | Native gate |
|---|---:|---:|---:|---:|---:|---:|---|
| `r1_winner` | 0.0 | 34/39 | 0.314463 | 0.233690 | 0.240331 | 4/4 | pass |
| `strong_competent_baseline` | 0.0 | 34/39 | 0.167081 | 0.108291 | 0.137154 | 4/4 | pass |
| `decoupled_or_static` | 0.0 | 34/39 | 0.283858 | 0.184631 | 0.187488 | 4/4 | pass |
| `standalone_bypass` | 0.0 | 5/39 | 0.349982 | 0.298127 | 0.309286 | 4/4 | fail |
| `nop` | 0.0 | 10/39 | 0.349176 | 0.297200 | 0.308086 | 4/4 | pass |
| `dev` | 1.0 | 39/39 | 0.131714 | 0.089822 | 0.099968 | 0/4 | pass |
| `fresh` | 1.0 | 39/39 | 0.132059 | 0.089749 | 0.099862 | 0/4 | pass |
| `regression` | 1.0 | 39/39 | 0.130608 | 0.089185 | 0.099343 | 0/4 | pass |

The static policy uses the full reference atlas. It rotates four groups, uses every aliquot and fits both founders independently per draw under steady-state mixing. The standalone control uses Python average linkage with clade-constrained calls and the starter monitor. The nop retains the complete starter. All five controls completed the serial protocol. No forced exception, malformed response or deliberate timeout is involved.

### Strong baseline against all regime ceilings

| Regime | Influx | Limit | Burden | Limit | Late burden | Limit |
|---|---:|---:|---:|---:|---:|---:|
| dilution | 0.169555 | 0.172 | 0.110772 | 0.117 | 0.140384 | 0.13 |
| retention | 0.164548 | 0.158 | 0.117094 | 0.12 | 0.148691 | 0.132 |
| replacement | 0.173548 | 0.17 | 0.121985 | 0.123 | 0.151574 | 0.132 |
| slow | 0.160377 | 0.154 | 0.077758 | 0.086 | 0.102240 | 0.102 |

## Six axes and 27 quality limits

For ceilings the margin is 100 × (1 − observed / limit). For the two positive likelihood advantage floors it is 100 × (1 − limit / observed). Extreme denotes the least favorable individual case. The evaluator uses unrounded numbers. Exact structural checks and resource budgets are separate.

| Measure | Limit | Development | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|
| engine_tree pooled | 0.505 | 0.406582 | 19.49% | 0.402088 | 20.38% |
| engine_tree extreme | 0.665 | 0.533898 | 19.71% | 0.533898 | 19.71% |
| advantage pooled | 0.18 | 0.222870 | 19.24% | 0.220371 | 18.32% |
| advantage extreme | 0.104 | 0.129676 | 19.80% | 0.129676 | 19.80% |
| tree pooled | 0.172 | 0.137741 | 19.92% | 0.143007 | 16.86% |
| tree extreme | 0.405 | 0.325301 | 19.68% | 0.325301 | 19.68% |
| order pooled | 0.048 | 0.038218 | 20.38% | 0.040145 | 16.37% |
| order extreme | 0.127 | 0.102379 | 19.39% | 0.102379 | 19.39% |
| calls pooled | 0.0217 | 0.017448 | 19.59% | 0.018053 | 16.81% |
| calls extreme | 0.053 | 0.042519 | 19.78% | 0.042519 | 19.78% |
| mixtures pooled | 0.0288 | 0.023148 | 19.63% | 0.023056 | 19.94% |
| mixtures extreme | 0.066 | 0.052980 | 19.73% | 0.052980 | 19.73% |
| pooled influx | 0.164 | 0.131714 | 19.69% | 0.132059 | 19.48% |
| pooled burden | 0.112 | 0.089822 | 19.80% | 0.089749 | 19.87% |
| pooled late | 0.125 | 0.099968 | 20.03% | 0.099862 | 20.11% |
| dilution influx | 0.172 | 0.138750 | 19.33% | 0.138592 | 19.42% |
| dilution burden | 0.117 | 0.093382 | 20.19% | 0.092779 | 20.70% |
| dilution late | 0.13 | 0.104221 | 19.83% | 0.104628 | 19.52% |
| retention influx | 0.158 | 0.126548 | 19.91% | 0.124826 | 21.00% |
| retention burden | 0.12 | 0.095727 | 20.23% | 0.094397 | 21.34% |
| retention late | 0.132 | 0.106007 | 19.69% | 0.104003 | 21.21% |
| replacement influx | 0.17 | 0.135932 | 20.04% | 0.135995 | 20.00% |
| replacement burden | 0.123 | 0.098162 | 20.19% | 0.098334 | 20.05% |
| replacement late | 0.132 | 0.105600 | 20.00% | 0.105231 | 20.28% |
| slow influx | 0.154 | 0.125103 | 18.76% | 0.128349 | 16.66% |
| slow burden | 0.086 | 0.068938 | 19.84% | 0.070931 | 17.52% |
| slow late | 0.102 | 0.081996 | 19.61% | 0.083977 | 17.67% |

## Runtime and repeatability

| Run | Verification seconds | Budget / time | Native seconds | Budget / time | Max child GiB |
|---|---:|---:|---:|---:|---:|
| dev | 181.742 | 8.25× | 36.811 | 6.52× | 0.3503 |
| fresh | 190.641 | 7.87× | 36.084 | 6.65× | 0.3502 |
| dev_repeat | 134.433 | 11.16× | 13.167 | 18.23× | 0.3506 |
| fresh_repeat | 138.168 | 10.86× | 11.535 | 20.81× | 0.3506 |
| regression | 183.733 | 8.16× | 37.206 | 6.45× | 0.3508 |

The 1500 s verifier budget includes a clean rebuild and all sessions. It was increased from 1200 s for the doubled stream length and two-fraction measurements. Build, aggregate direct and single-session caps are 320, 240 and 120 s respectively to accommodate shared host contention. The two-CPU and 4096 MiB allocation, 3 GiB peak child gate and agent budget are unchanged. The repeated runs agree on quality scores, every case and reply digests after excluding time and RSS. The private contract check compares all 27 table entries with the verifier constants. The private audit recomputes aggregates and checks the full control matrix. The analytic assay check covers all three state recurrences, depletion after assay failure, position-dependent mixing, reset, committed losses and malformed replies. The public smoke remains the two tiny format fixtures. The anonymity scan includes decompressed NPZ content, solution and tests. Public file hashes are in `PUBLIC-HANDOFF.md`.

## Reproduction

Use the benchmark root and the installed ARM64 base image. Each invocation isolates the control in a disposable offline container with a two-CPU quota and explicit BLAS, OpenMP, MKL and Torch thread limits.

```bash
id=bme-153-genomeresear-scistree2-enables-lar
c=authoring/$id/a-controls
docker build -t bmebench-a-$id:r2 tasks/$id/environment
python3 -B "$c/prepare2.py"
bash "$c/check2.sh"
for label in archived r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop
do
  "$c/run2.sh" "$label"
done
for label in regression dev fresh dev_repeat fresh_repeat
do
  "$c/run2.sh" oracle "$label"
done
python3 -B "$c/integrity2.py"
python3 -B "$c/limits2.py"
python3 -B "$c/audit2.py"
docker rmi -f bmebench-a-$id:r2 || true
```
