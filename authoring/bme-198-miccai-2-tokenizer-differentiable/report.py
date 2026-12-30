"""Render handoff facts from checked Docker receipts."""
from check import *
from subprocess import run
run(['python3','-B',str(a/'check.py')],check=True)
src=json.loads((a/'seed_spec.json').read_text())
fresh=(a/'logs/holdout.seed').read_text().strip()
summary={n:read(n)['summary'] for n in oracle+timed+controls}
slow=max(summary[n]['elapsed_sec'] for n in timed)
parallel=max(summary[n]['elapsed_sec'] for n in oracle)
peak=max(summary[n]['peak_rss_mib'] for n in oracle+timed)
balance=max(r['max_imbalance'] for n in oracle for r in summary[n]['scans'])
margin=[100*(1-c['details']['value']/c['details']['limit']) for n in oracle for c in read(n)['cases'] if c['family']=='global_pooled_and_worst_slas']
strong=summary['strong_competent_baseline']
lines=[]
emit=lines.append
emit(f"""# Role A · Round 1 · registered CT memory

The recovered Round 0 submission passes the archive and fails all six new regimes. The upgraded baseline satisfies all conservation and autograd checks but fails on five studies in four regimes. The final oracle passes all 52 checks on every run. Its ten continuous margins across the cohorts span {min(margin):.2f}% to {max(margin):.2f}%. The slower of the two serial verifier runs took {slow:.3f} seconds of 600 ({600/slow:.2f}×). The slowest concurrent repeat took {parallel:.3f} seconds ({600/parallel:.2f}×). Maximum reported peak RSS was {peak:.2f} MiB.

## System and changes

This is one offline CT tokenizer integration task in T11_BHI on the CPU neuro-signal stack. See PROVENANCE.md for the paper and source map. The source revision is `{src['head_sha']}`. The source relative attention file is byte-identical. The upstream spatial and temporal layers process each phase, the adapted differentiable selector and dyadic pooling form the memory, and the original cross-attention path with log prior reads it. The complete MIT notice remains under tests. These are simulated workstation requirements. They have no patient validation.

* A registered series has four acquisitions. A rapid component and retained tissue component drive different enhancement histories in thorax, abdominal liver, cranial, vascular, thick-slice drift and low-SNR metal phantoms. The measurements use independent acquisition noise, HU clipping, four windows, patch means and contextualization. All phases are available at calibration. No claim of online causality is made.
* Each of 24 slots retains two weighted patch trajectories. The same weights serve every phase, question and channel. Twelve pair and six quartet means are formed before peak detection. Earlier enhancement is retained even when the local signal falls. Pooling tracks whose peaks occur at different times changes later keys, posteriors, readouts and Jacobians. The peak operation, sparse track budget and tracer model extend the source architecture.
* Seven hard equalities conserve the baseline spatial centroid and the four pre-enhancement mean attenuations under fine probabilities. The largest absolute residual in any final run was {balance:.3g} against 2e−8. This is a numerical equality tolerance. Relative headroom is measured on the five quality axes under both locks.
* A six-track pilot left the joint fixed-candidate control too close to the oracle (logs/condev.log and logs/strongprobe.log). The two-track hardware budget forces a discrete choice of a line segment for every slot. The fifth axis isolates contrast changes. All quality limits were fixed before drawing the first validation cohort.

A counterfactual history audit holds baseline, venous and delayed frames fixed. Replacing the arterial frame with baseline changes the delayed enhanced attenuation on every study, including 219 of 924 tracks on CTA B. Its delayed two-channel read RMS difference is 0.004685. The largest observed difference is 0.010011 on low-SNR metal A. These are diagnostics, excluded from scoring. See logs/history.log.

## Recovery and negative controls

The trial artifact manifest contained no solver file bundle. `a-controls/r0_winner/recover.py` extracts eight writing commands and ten subsequent patches from the recorded command and session logs. Commands 41 and 43 had their later timing probes stopped after writing their files. The reconstruction matched the final recorded source line numbers. The installed three files are pinned in SHA256SUMS. On the archived Round 0 image contents and tests the winner scored 38/38 and 1.0. All 48 study errors exactly match the original Harbor receipt. The same files passed all six integrity checks, all four interface/resource checks and all eight gradient tests on Round 1. All twelve conservation checks, all twelve study ceilings and all ten aggregate checks failed.

The strong control uses the coupled four-phase forward and reverse model on all five axes, density-weighted hierarchical clustering, five starts and 96 local and global candidates per slot. It optimizes selection and all mass logits with L-BFGS, prunes to two, refits, adjusts weights and enforces the seven equalities with augmented Lagrangian and minimum-norm correction. It passes 45/52. Its curve RMS averages {strong['pooled']['enhancement_curve']:.8f} against 0.00204 and reaches {strong['worst']['enhancement_curve']:.8f} against 0.00290. Thorax, abdomen, coarse drift and metal fail. It passes all eight other aggregate quality checks.

The static control optimizes the prior single-volume joint objective on phase averages, then broadcasts the resulting field. The standalone control produces correct dense series reads and verifies its own derivative outside the library. The starter remains untouched for nop. Missing calibration outputs receive no quality credit. Counts are smaller when no track memory exists to check.

| Control | Passed | Reward | Regimes missing quality | Conservation passes | Seconds |
|---|---:|---:|---:|---:|---:|""")
for n in controls:
    d=read(n)
    valid='pooled' in summary[n]
    emit(f"| {n} | {d['counts']['pass']}/{d['counts']['total']} | {summary[n]['reward']} | {len(misses(d)) if valid else 'no memory'} | {d['families']['track_conservation']['pass'] if valid else 'n/a'} | {summary[n]['elapsed_sec']} |")
emit("""
### Per-regime curve maxima

All columns use the same worst-case limit of 0.00290.

| Regime | Recovered winner | Joint baseline | Dev oracle | Fresh oracle |
|---|---:|---:|---:|---:|""")
for regime in strong['regime_maxima']:
    vals=[summary[n]['regime_maxima'][regime]['enhancement_curve'] for n in controls[:2]+[oracle[0],oracle[2]]]
    emit('| '+regime+' | '+' | '.join(f'{v:.8f}' for v in vals)+' |')
emit("""
## Oracle

The solution optimizes joint log partitions, first and mixed moments and baseline-subtracted responses. Analytic adjoints follow the peak register backward to previous phases. Candidate supports contract progressively with new directional proposals, followed by partial support exchanges. It smooths the peak during search and restores the exact update. Whitened linear diagnostics, an augmented Lagrangian and a final small least-squares correction enforce conservation. The readout uses the fixed head and differentiable posterior covariance.

The initial oracle passed validation seed 455390174 but had only 11.26% worst attenuation headroom there. Its two runs remain in logs/fresh1 and logs/fresh2, with the initial solution in pilot/first.py. We added a high-order norm refinement for studies approaching a worst ceiling. It retains a feasible improvement in maximum relative error. The public limits, study generator and scoring logic stayed fixed. A private verifier header was anonymized. See logs/freeze.sha256 and logs/final.freeze.sha256.

The second draw (283618911) passed all checks but the worst localization headroom was 12.10%. Its repeat receipts are logs/fresh-final1 and logs/fresh-final2. We added a single pass of nearby endpoint substitutions when an error exceeds 84% of its ceiling. We refit continuous variables after each candidate substitution and compare the coupled objective. The pilot solution snapshots are pilot/first.py and pilot/second.py.

We drew the final holdout after freezing the updated solution. The primary receipts are dev-proof1, dev-proof2, holdout1 and holdout2. The additional pilot-proof and fresh-proof receipts rerun both earlier draws with the same final solution. The only change for fresh cases is the cohort seed, applied by a private read-only generator mount. This changes registered offsets, lesions where stochastic, bolus gain, phase noise and query and gate perturbations. The same protocol families and panel centres are used. Both repetitions have identical study errors on their respective cohorts. All earlier raw receipts remain available.

| Docker receipt | Cohort seed | Passed | Reward | Seconds | Timeout factor | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|""")
for n in oracle+timed:
    s=summary[n]
    seed=72503 if n.startswith('dev') else fresh if n.startswith('holdout') else 455390174 if n.startswith('pilot') else 283618911
    emit(f"| {n} | {seed} | 52/52 | {s['reward']} | {s['elapsed_sec']} | {600/s['elapsed_sec']:.2f}× | {s['peak_rss_mib']} |")
emit("""
The runtime benchmark runs development and holdout one at a time with no other Role A containers for this task. The earlier six receipts came from three concurrent runs on the shared host. One development repeat (157.850 s) fell below 4× headroom under that load. Each container had two CPUs and the same thread limits. The serial reruns use the identical image, seeds, solution, 600-second budget and verifier. Scores are identical across both schedules. The runtime margin depends on contention.

## Quality evidence

Each value is a mean of twelve study RMS errors or the largest of the six within-regime maxima. Each study must also pass the common ceiling. Margins use 100 × (1 − error / limit), rounded only for display.

| Lock | Axis | Limit | Dev | Margin | Fresh | Margin | Pilot 1 | Margin | Pilot 2 | Margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|""")
for lock in ['pooled','worst']:
    for k in strong[lock]:
        cap=next(c['details']['limit'] for c in read(oracle[0])['cases'] if c['case']==lock+'_'+k)
        row=f'| {lock} | {k} | {cap:.5f} |'
        for n in [oracle[0],oracle[2],oracle[4],oracle[5]]:
            val=summary[n][lock][k]
            row+=f' {val:.8f} | {100*(1-val/cap):.2f}% |'
        emit(row)
emit("""
## Audit and reproduction

Run on linux/arm64 using the neuro-signal base. Build from the task's environment directory with the tag below. From this private authoring directory the following commands reproduce the checks. The wrapper sets all four thread caps to two, limits the container to two CPUs and 3 GiB, disables networking, times out at 600 seconds and removes the container on exit. Each receipt is under logs/<mode>/ with console output in logs/<mode>.log. For the archive replay use the archived environment for the build and the same tag before rebuilding Round 1. The archived replay receipt is retained in logs/archive.

```bash
id=${PWD##*/}
docker build -t "bmebench-a-$id:r1" "../../easy-pool/${id}__round-0/environment"
./run.sh archive bash -ec 'cp /controls/r0_winner/codec/*.py codec/ && /tests/test.sh'
docker build -t "bmebench-a-$id:r1" "../../tasks/$id/environment"
./verify.sh r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop
./verify.sh dev-proof1 dev-proof2 holdout1 holdout2 pilot-proof fresh-proof
./verify.sh dev-serial holdout-serial
./run.sh audit-final bash -ec '/solution/solve.sh && python3 smoke.py && python3 /controls/audit.py'
./run.sh history python3 /controls/memory_audit.py
python3 -B check.py
docker rmi -f "bmebench-a-$id:r1" || true
```

The public smoke contains a shape check on identical phases. In logs/audit-final.log the independent packer and public implementation agree to 6.67e−16 in values and 1.78e−15 in reverse derivatives across twelve studies. The optimizer's metric implementation agrees with the verifier to 2.23e−16. The objective passed 72 directional derivative comparisons with maximum scaled discrepancy 1.22e−7. The binary verifier independently checks forward and reverse readout accuracy, ties, extreme logits, unnormalized gates, input preservation, interleaved repeatability and resource use. The solver-view checksums and anonymity audit are in PUBLIC-HANDOFF.md. Earlier Role B and C reports describe Round 0 only. The temporary image and all task containers were removed (logs/cleanup.log).
""")
(a/'A-REPORT.md').write_text('\n'.join(lines))
status=json.loads((a/'r0/A-STATUS.json').read_text())
status.update(status='ready_for_b',round=1,wrong_controls_failed=5,strong_baseline_failed_regimes=len(misses(read(controls[1]))),
    real_system_mechanisms=['Four registered CT phases and irreversible post-pooling enhancement','Shared two-track selection with seven conserved moments','Differentiable multi-scale query readout and enhancement curves'],
    oracle_rewards={n:summary[n]['reward'] for n in oracle+timed}, control_rewards={n:summary[n]['reward'] for n in controls},
    fresh_seed=int(fresh),dev_seed=72503,oracle_max_sec=max(parallel,slow),serial_max_sec=slow,serial_runtime_headroom_factor=round(600/slow,3),concurrent_runtime_headroom_factor=round(600/parallel,3),
    headroom_pct=[round(min(margin),3),round(max(margin),3)],r0_archive_reward=1.0,hidden_checks=52)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
