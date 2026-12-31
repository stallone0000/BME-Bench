from verify_runs import *
import sys
a=root
task=a.parents[1]/'tasks'/a.name
seed='48031637'
dev=load('oracle')
fresh=load('fresh/'+seed)
methods=['oracle','r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
report="""# Role A hardening report for Round 1

## Decision

Round 1 is ready for independent Role B review. The installed reference adapter and all five controls were run on ARM64 in offline Docker containers using two CPUs, two threads per requested library, 4 GiB container memory and a 3072 MiB combined peak RSS ceiling. The shipped verifier uses the frozen decoder in a separate process. Role B and C reports already in this folder describe Round 0. They are historical evidence.

## Round 0 reproduction

I read the prior blind report before editing. The task matched the archived tree apart from the archive's administrative files. The winner was reconstructed by replaying the six writes from Harbor trial RXGofUz. The step 43 listing matched the intermediate file byte for byte. After the final step 45 patch the recovered adapter passed the archived Docker verifier 24/24. Its five across-cohort means rounded to six places were 0.065321, 0.017051, 0.039887, 0.059803 and 0.033123, matching the original run. See a-controls/r0_winner, r1/reconstruct, results/r1/winner-checksums.txt and results/r1/archive.

## What changed

The integrated method, inputs, output ranges, prefix, frozen deployment path, chronological recurrence and minimal smoke batch remain compatible. See architecture.md for the inference problem and PROVENANCE.md for the pinned upstream source. The previous assumptions of unit geometric mean and a fixed spatial mixing direction fail with conductive bridges and independent gain steps. Probe measurements carry noise and can be missing. The shared reference and sparse post-gain motion occupy the same bands as the target. The cohort filter program acts on the sources only. Calibration subjects and query subjects are disjoint.

The 12 independent sessions contain 80 calibration and 320 query subjects each. The four conditions stress conductive bridging, contact motion, spatial overlap and fast low-signal responses respectively. There are 4,800 trials per run. No patient recordings or external model downloads are used. CPU time and memory are bounded. The full trial is available offline.

The new quiet-window test measures false excursions in weak active coordinates. Increasing shrinkage can help this metric and hurt suppression. Temporal smoothing and spatial pooling trade change fidelity and hemispheric contrast against noise. Style error affects both baseline and the amplitude of the recovered content. The six pooled RMS values combine scalar errors across sessions before the square root. The other 24 values take the worst individual session in each regime separately for each error. The scalar masks are strict and ceiling comparisons use full precision. Margin (%) = 100 × (1 − error / ceiling).

The installation was also exercised with forward hooks. All four layers executed once and each dynamic layer selected transitions 16 times. Changing only the removal gate logits from 6 to −20 raised suppression RMS from 0.08767 to 0.40218 and reconstruction RMS from 0.04718 to 0.34507. Independent numerical checks covered the contact graph, pilot orthogonality, source RMS and all six residual calculations. See results/r1/final-physics.log. On the first wet session, shrinking active deviations toward the prior by 20% improved quiet RMS from 0.03970 to 0.03203 but worsened suppression from 0.08767 to 0.14970. In the first rapid session, moving 20% of the grid weight to each neighboring window raised change error from 0.06027 to 0.08737. Both interventions held the prior, log precision and decoder fixed.

## Docker controls

The upgraded baseline uses the same changing bridge inference, matched telemetry, common-reference regression, high-leverage burst trimming, calibration correction, population covariance, robust rest fit and decoder compensation as the reference. It treats the measured gains as fixed in the source inversion. Its variance model allows greater uncertainty. The reference also updates gains using cortical and nuisance residuals jointly. The decoupled control is the prior Role A oracle with smooth reciprocal gains. The standalone control places the entire working estimator outside the adapter, leaving the installed entry point untouched. The nop leaves the whole starter untouched.

| Adapter | Reward | Checks | Failed sessions | Failed regimes | Prepare s | Verifier wall s |
|---|---:|---:|---:|---:|---:|---:|
"""
for name in methods:
 d=load(name)
 c=clean_cases(d)
 fails=[k for k in c if not k['passed']]
 report+=f"| {name} | {d['reward']} | {d['counts']['pass']}/{d['counts']['total']} | {len(fails)}/12 | {len(set(k['family'] for k in fails))}/4 | {d['runtime']['total_prepare_sec']} | {(out/name/'wall.txt').read_text().strip()} |\n"
report+="""
A physical bound failure skips continuous scoring of that session. Incomplete scores fail the pooling check. The controls all completed the 12 calls, passed integrity and resource checks and failed on the decoded outputs. The previous Role A estimator also crossed the physical resting-profile bound in two sessions.

| Pooled RMS | Ceiling | Oracle | Prior winner | Upgraded baseline |
|---|---:|---:|---:|---:|
"""
for k,m in dev['metrics']['pooled'].items():
 report+=f"| {k} | {m['ceiling']:.4f} | "+' | '.join(f"{load(name)['metrics']['pooled'][k]['value']:.6f}" for name in methods[:3])+' |\n'
report+=f"""
## Calibration and validation

I used the development suite starting at seed 391853 and two additional development sweeps starting at 653712 and 874183. During development I found that a missed motion burst could move all six log amplitudes at once. The reference now bounds the influence of large positive innovations before conditioning the joint posterior. Opposed instrument tilt levels keep the average acquisition difficulty more uniform.

The initial stress run at 62048371 scored 1.0 but margins ranged from 13.5% to 26.1%. I included it in development when recomputing ceilings. At 92731058 the adapter again scored 1.0 and rapid subject headroom was 12.2%. I increased that ceiling from 0.0349 to 0.0362. Both runs are regression data. All oracle weights and code were fixed before these two runs.

The final development suite uses 391853 and the unseen suite uses {seed}. Each suite regenerates all data including filter programs and calibration subjects. The validation driver changes only the cohort specifications by seed and log destination. It calls the same verifier main function. Every cohort result matched exactly on independent repeats. The last session also passed fresh-process replay inside every run. Headroom refers to the six pooled and 24 worst-session tests. The numbers are measured on these suites and do not guarantee the same margins for every possible random draw.

| Scope | Error | Limit | Development RMS | Margin | Validation RMS | Margin |
|---|---|---:|---:|---:|---:|---:|
"""
for group,items in dev['metrics'].items():
 for key,v in items.items():
    y=fresh['metrics'][group][key]
    assert y['ceiling']==v['ceiling']
    report+=f"| {group} | {key} | {v['ceiling']:.4f} | {v['value']:.6f} | {v['headroom_pct']:.2f}% | {y['value']:.6f} | {y['headroom_pct']:.2f}% |\n"
folders=['oracle','repeat/391853','fresh/'+seed,'repeat/'+seed]
walls=[float((out/f/'wall.txt').read_text()) for f in folders]
prepare=[load(f)['runtime']['total_prepare_sec'] for f in folders]
peak=max(float(k['detail'].split('=')[1].split()[0]) for f in folders for k in load(f)['cases'] if k['name']=='resource_memory_budget')
report+="""
## Runtime and repeatability

| Run | Checks | Reward | Prepare s | Verify s | Min margin | Max margin |
|---|---:|---:|---:|---:|---:|---:|
"""
for f,wall,dt in zip(folders,walls,prepare):
 d=load(f)
 lo,hi=summary(d)
 report+=f"| {f} | {d['counts']['pass']}/{d['counts']['total']} | {d['reward']} | {dt:.3f} | {wall:.3f} | {lo:.2f}% | {hi:.2f}% |\n"
report+=f"""
The slowest oracle preparation used {max(prepare):.3f} of 240 s ({240/max(prepare):.1f}×). The slowest measured verification used {max(walls):.3f} of 600 s ({600/max(walls):.1f}×). Wall measurements for tests/test.sh include interpreter startup and use integer seconds. The seed driver times the verification function within its interpreter. Combined peak RSS was at most {peak:.1f} MiB. These are manual Docker measurements. No new Harbor leaderboard trial was conducted.

## Reproducibility and scope

From this private directory run r1/build, then r1/recheck. The run wrapper uses ephemeral sql-prefixed containers with network disabled, a two-CPU quota, four two-thread environment pins, memory and swap limits, and an exit trap. Tests, solution and controls are mounted read-only. The tag is bmebench-a-{a.name}:r1. Remove that exact tag after reproduction.

Results are under results/r1. The five control folders and the four run folders in the table are authoritative. Earlier pilot, design, training and regression directories contain intermediate settings. Frozen file hashes and image identity are in frozen.sha256 and image.txt. The public manifest is PUBLIC-HANDOFF.md. The audit compared the classes and MIT notice against the pinned checkout, parsed the Harbor configuration, checked syntax and searched for identifying strings. The public smoke is unchanged and contains only random arrays and interface assertions. No private trajectory, regime generator, control or estimator enters the public image.
"""
(a/'A-REPORT.md').write_text(report)
