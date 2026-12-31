from validate import *
import hashlib
oracle=[get(n) for n in runs]
wrong={name:get(name) for name in controls}
old=get('replay_old')
orig=json.loads(next((a.parents[1]/'synth/harbor-jobs').glob('bme-sol-bme-219-physicsinmed-mod-r0-a1-1798698889/*/verifier/results.json')).read_text())
def summary(d):return d['families']['pooled_sla_and_resources']
def met(d):return summary(d)['metrics']
def fails(d):return sum(bool(v['fail']) for _,v in regimes(d))
assert all(old['families'][n]['means']==v['means'] for n,v in regimes(orig))
assert summary(old)['pooled']==summary(orig)['pooled']
margins=json.loads((base/'margins.json').read_text())
slow=max(met(d)['wall_sec'] for d in oracle)
allm=[x for table in margins.values() for row in table.values() for x in row]
def values(seq):return ' | '.join(f'{x:.6f}' for x in seq)
def marginrow(seq):return ' | '.join(f'{x:.2f}%' for x in seq)
lines=[]
add=lines.append
add(f'''# Role A · Round 1 · Bilateral elective planning

Ready for independent Role B review. The archived winner passes {old["counts"]["pass"]}/590 on Round 0. On the new verifier it scores 0.0. All five negative controls fail in Docker. The reference passes all 320 checks on each of six runs. Across the three distinct suites, every one of the 105 individual means has {min(allm):.2f}% to {max(allm):.2f}% headroom. The slowest reference run took {slow:.3f} seconds, giving {570/slow:.2f}× against the inner 570-second limit.

## Grounding and escalation

This remains one T10_TDST CPU task. The graph, modality model, bilateral prior and posterior, unilateral priors, two editable modules, interfaces, paired draws, and all 256 joint omission events are retained. The graph and model sources match the archived starter. See PROVENANCE.md for the upstream checkout, study mapping and limits. Its license remains in tests/NOTICE. The dose engine and dynamic organ scan are engineering phantoms with no patient data or clinical claims.

The original solver priced the eight lowest subregion doses. That loses the location of function in a partially spared organ. Each patient now has a latent normalized reserve map per structure and a transient blood-pool map. Each projection mixes tissue compartments and structures. A short washout window, changing gain and offset, unknown spatial correlation, dead bins and heavy-tailed streaks complicate the separation. Only the physical observation model and available measurements are public. The grader holds the latent map outside the case and scores what was actually irradiated.

A candidate must protect a common eight of twelve subregions across offsets in each structure while meeting the original per-sample limits. Shaped fields can treat adjacent levels together. More economical paths can cost organ dose, and obliques can cost cord dose and setup robustness. Every subregion counts toward its organ's functional loss. Partial coverage of omitted levels now reduces a posterior-weighted squared deficit. Credible geographic risk still depends on the mask alone. This separates the prescription decision from the continuous disease-control incentive. On development, {sum(v['volume_active'] for _,v in regimes(oracle[0]))} of 240 plans touched the volume cut point within dose tolerance and {sum(v['omitted_dose'] for _,v in regimes(oracle[0]))} delivered over 0.1 guaranteed dose to at least one omitted level.

Six independent regimes vary spread, missing or discordant scans, acquisition quality, path sharing, setup sensitivity and cord pressure. Each contains 40 cases, balanced between two minimum prescription sizes. The 320 checks comprise 30 integrity and evidence checks, 12 boundary and repeat checks, 240 case checks, 30 regime means, five pooled means and three resource checks. The independent probability reference uses explicit state likelihoods and event indicators. Live method traces, input snapshots, finite float64 checks and dose recomputation are retained. The public smoke checks shapes only.

## Reference

The solver evaluates the supplied drainage graph for every paired draw. Subset masses recover miss probabilities. A robust nonlinear fit jointly estimates two compartment maps and frame responses using the known organ totals. The planner ranks candidate protected volumes from beam footprints and inferred reserve. It compares low-burden eligible masks in a common-fluence LP with a conservative piecewise-linear majorant of the quadratic deficit, an internal 0.43 target and organ envelope variables. It is a deterministic heuristic with a shortlist, without a global optimality or arbitrary-library feasibility guarantee. It uses no hidden regime labels, fixtures, patient identifiers, seeds or verifier imports.

## Replay and discrimination

The original trial edits are reconstructed by r1/recover.py from the archived starter, two recorded file-writing commands and all three patches. The three files are in a-controls/r0_winner with checksums in r1/winner.sha256. The archived replay reproduces the original recorded means exactly across all twelve regimes and five pooled losses. No API adapter is needed. The table below uses the Round 1 tests and frozen development seed.

| Control | Reward | Checks passed | Failed regimes | Ipsi | Contra | Swallow | Bath | Residual | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|''')
for name,d in [('reference',oracle[0]),*wrong.items()]:
    nums=values(summary(d)['pooled'].values()) if 'pooled' in summary(d) else '— | — | — | — | —'
    add(f"| {name} | {d['reward']} | {d['counts']['pass']}/320 | {fails(d)}/6 | {nums} | {met(d)['wall_sec']} |")
add('''
The archived winner meets every case requirement, including dose volume, but misses the three functional ceilings and the residual ceiling in all six regimes and in the pool. This accounts for all 28 failures. The strong baseline uses the same posterior, robust delivery, candidate mask selection, and residual control. It calibrates each frame on a uniform phantom by iterative robust regression, then demixes both compartments by clipped ridge regression with total constraints. Its two-stage estimates steer dose to the wrong tissue despite physical feasibility. An earlier longer acquisition allowed this baseline to match the reference. Development therefore moved to a short acquisition with heterogeneous background correlations. The static control uses uniform reserve, a minimum-size lowest-miss mask and the same delivery constraints. The standalone control computes exact direct products and carries the full planner, but fails live upstream call checks. The no-op leaves the starting files intact. Incomplete scores are shown as dashes.

## Repeated Docker verification

All runs used the ARM64 image built as bmebench-a-bme-219-physicsinmed-modeling-bilateral-ly:r1, network disabled, 3 GiB, two CPUs and the four two-thread environment caps. The task verifier ran via tests/test.sh. This is direct Docker verification. The archived B and C reviews and any prior Harbor results cover Round 0 only. No Round 1 Harbor or new model-gate outcome is implied.

| Run | RNG base | Reward | Seconds | CPU seconds | RSS MiB | Cgroup MiB | Time ratio | Output digest prefix |
|---|---:|---:|---:|---:|---:|---:|---:|---|''')
for i,(n,d) in enumerate(zip(runs,oracle)):
    m=met(d)
    add(f"| {n} | {seeds[i//2]} | {d['reward']} | {m['wall_sec']} | {m['cpu_sec']} | {m['peak_rss_mib']} | {d['peak_mib']:.1f} | {570/m['wall_sec']:.2f}× | {d['output_sha256'][:16]} |")
add('''
A preliminary implementation made many small threaded matrix calls. One repeat took 145.529 seconds under load. The final verifier evaluates the event table in batches. The reference and two-stage control restrict their small reconstruction systems to one BLAS worker. This leaves the score definitions, ceilings, patient generation rules and seeds intact. The independent scalar and batched references agreed within 8e-16 on 111 cases, and a direct state-sum check of all five scores on 24 phantoms agreed within 6e-15. See r1/check.log and r1/comparison.json. The final timings above include the verifier, all inference, all planning and all checks.

Both held-out bases were drawn after calibration and retained for the performance rerun. Only the regime RNG base changes in the temporary verifier copy. Boundary and evidence probes remain fixed. Each pair has identical SHA-256 over all scored fields, posterior arrays, miss tables, weights and losses. The headroom below is 100 times one minus mean divided by its published ceiling. Each regime row uses the regime ceiling. Pooled rows use the tighter pooled ceiling.

| Run and group | Ipsi | Contra | Swallow | Bath | Residual |
|---|---:|---:|---:|---:|---:|''')
for n in runs[::2]:
    for key,row in margins[n].items(): add(f'| {n} · {key} | {marginrow(row)} |')
add('''
## Reproduction

Run from this authoring directory. Build with the exact tag from the task environment directory. Run r1/replay for the archive, r1/run LABEL oracle BASE for each suite, or replace oracle with the control name and omit BASE for development. Use a new LABEL for a new run. The scripts clean up containers on exit. Remove the task-specific image when finished. The frozen evidence is under r1/final/<run>/ with results.json, reward.txt and peak. Run python3 r1/validate.py to check the control matrix and all unrounded margins. The frozen file checksums, build log, public digest manifest and private replay sources support independent review. Earlier calibration and historical snapshots are segregated under r1/design and r1/historical. Only the files listed in PUBLIC-HANDOFF.md belong in a blind review.''')
(a/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
status=json.loads((base/'historical/A-STATUS.json').read_text())
status={k:status[k] for k in ['status','task_id','subdomain','stack','gpu_required','repo_url','commit_sha']}
status.update(status="ready_for_b",round=1,verification='ARM64 Docker direct',total_hidden_cases=320,scored_phantoms=240,regimes=6,oracle_reward=1.0,oracle_runs=6,wrong_controls_failed=len(wrong),strong_baseline_failed_regimes=fails(wrong[controls[1]]),r0_replay_reward=old['reward'],r0_winner_reward=wrong['r0_winner']['reward'],oracle_verify_sec=slow,runtime_headroom=round(570/slow,3),continuous_headroom_pct=[round(min(allm),4),round(max(allm),4)],pooled_headroom_pct={n:summary(get(n))['pooled_headroom_pct'] for n in runs[::2]},controls={n:dict(reward=d['reward'],failed_regimes=fails(d)) for n,d in wrong.items()},seeds=seeds,output_sha256={n:get(n)['output_sha256'] for n in runs},real_system_mechanisms=['paired lymphatic graph and credible joint omission risk','latent two-compartment functional imaging under detector drift','common-volume robust inverse planning and posterior-weighted microscopic deficit'])
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
