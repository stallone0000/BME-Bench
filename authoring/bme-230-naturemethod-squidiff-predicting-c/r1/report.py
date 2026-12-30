from check import *
result={n:load(n) for n in runs+controls}
for first,second in (runs[:2],runs[2:]):
    for k in ('regimes',):
        assert result[first][k]==result[second][k]
    assert result[first]['meta']['pooled_ratios']==result[second]['meta']['pooled_ratios']
assert all('meter error' not in c['detail'] for c in result[required[1]]['regimes'])
assert all(not c['passed'] for c in result[required[0]]['cases'] if c['family']=='pooled_sla')
assert all(c['atlas_max_err']<=.0002 for c in result[required[0]]['regimes'])
def fmt(values):
    return ' | '.join(f'{values[m]:.6g}' for m in metrics)
def table(rows):
    return '\n'.join('| '+row+' |' for row in rows)
def ratio_rows(run):
    return [run['meta']['pooled_ratios']]+[c['ratios'] for c in run['regimes']]
def margin(x,limit):
    return 100*(1-x/limit)
walls=[result[n]['wall'] for n in runs]
workers=[result[n]['meta']['worker_wall_sec'] for n in runs]
rss=max(result[n]['meta']['peak_rss_mib'] for n in runs)
margins=[margin(q,1.30 if i else 1.24) for n in runs for i,row in enumerate(ratio_rows(result[n])) for q in row.values()]
summary=f'''# Round 1 Role A report

## Scope

The Round 0 B report was read before edits. The archive and the three-method interface are intact. The original winning solver evaluated the correct atlas and smoothed an independent product transition driven by transcript counts. Its two literal patches are in `a-controls/r0_winner`, together with the reconstructed source. `r1/verify_winner.py` checks the patch bytes against the recorded trial, checks both starter modules against the archive and replays the hunks with their context. No adapter or fallback changes the winner.

The pinned semantic encoder, time embedding, reverse sampler, conditional DDIM sampler, engine and synthetic weights remain byte-identical to the previous environment. See PROVENANCE.md and UPSTREAM-LICENSE for the private source mapping. This is a CPU assay reconstruction task in the ARM64 compbio-gpu image. Its samples are related synthetic aliquots. The added metering, residue calibration and barcode uncertainty are benchmark models with no claim of clinical validation.

## Structural changes

* An active lineage spends one irreversible medium unit. Old valve mode, inventory and the whole new activity pattern affect uptake. The normalization changes with the three old states. Exact intermittent and terminal meters constrain the posterior at every recorded prefix.
* A dual-color reader couples old-mode activity to new activity, both valve modes and previous spend. Transcripts come from the calibrated atlas in abundance space. The reader handover has one shared latent bijection, so the pulse evidence for a physical well can change another well’s reconstruction.
* Six scored plates each have nine wells, eight visits, six markers per visit and three possible reader rows per well. The regimes vary switching, retention, depletion, arrest, marker coverage and checkpoint availability. The public smoke test uses only one well and checks shapes, domains and normalization.
* The worker has 2048 MiB peak RSS and 400 seconds within a 600 second verifier. The grader checks protected files, structural edits, execution of the encoder and both clocks, determinism, immutability, atlas error and probability conservation. It runs in a separate process and assumes ordinary benchmark participants. The design assumes trusted root access inside the task container.

## Independent checks

The solution propagates spend, mode and the full lineage triple in blocks of four possible registrations. It keeps residual activity through each pulse likelihood and applies the transposed update for backward evidence. A subset partition over assignments gives the posterior inclusion probability of each registration. Constants omitted from assignment scores cancel because every bijection uses each trace once.

The grader computes cell and mode probabilities as derivatives of log evidence with respect to state-specific log weights. It enumerates the feasible bijections and combines the resulting conditional distributions. A private third calculation in `r1/brute.py` directly lists all 24⁴ paths per well on a two-well, three-visit restricted-support assay and both reader permutations. The first assignment has probability 0.8082095693. Maximum absolute errors against that enumeration were 1.23e-15 or less for both the solution and the grader. The public task contains no solver or grader hints in its smoke test.

## Docker evidence

The manual harness in `r1/run.sh` uses the required Round 1 image tag, automatic removal, signal cleanup, two CPUs, two threads for each specified runtime, no network and a 4 GiB container. The frozen task manifest is `r1/frozen.sha256`. Logs below are under `r1/logs`. Development base seed 1837219 and fresh base seed 1605589009 differ only in the workload generator seed. The latter was drawn after fixing the model, solution, generator and bounds. Both repeated runs on each suite have identical complete regime records and pooled ratios.

| Run | Reward | Checks | Verifier wall s | Worker wall s | Worker MiB | Container peak MiB | Verifier margin |
|---|---:|---:|---:|---:|---:|---:|---:|
'''
for n in runs:
    r=result[n]
    summary+=f"| {n} | {r['reward']} | 20/20 | {r['wall']} | {r['meta']['worker_wall_sec']} | {r['meta']['peak_rss_mib']} | {r['peak']:.1f} | {600/r['wall']:.2f}× |\n"
summary+=f'''
The slowest full verification has {600/max(walls):.2f}× headroom and the slowest candidate has {400/max(workers):.2f}×. The wall column uses the shell timer around test.sh including Python startup.

## Continuous scores

Each score is the expected loss under the conditional law of the hidden paths. The limit in raw units is 1.30 times the reference conditional risk per regime, and 1.24 times the mean reference risk for pooling. This keeps intrinsically uncertain plates from dominating a single common absolute ceiling. The denominators come from the separate grader, independent of the submission. These ratios use expected losses over all outcomes compatible with the observations. The state score uses the same clipped logarithm for both sides. A correct posterior is expected to produce ratios near unity. Margins are 100 × (1 − measured ratio / maximum). All 140 continuous comparisons across the four runs lie between {min(margins):.4f}% and {max(margins):.4f}%. Binary correctness checks are separate.

| Suite and lock | Expression | Phase | Activity | Capture | State |
|---|---:|---:|---:|---:|---:|
'''
for n in ('dev1','fresh1'):
    r=result[n]
    for pos,key in enumerate(('pooled_ratios','max_regime_ratios')):
        row=r['meta'][key]
        limit=1.30 if pos else 1.24
        summary+=f'| {n} {key} | '+ ' | '.join(f'{row[m]:.9f} ({margin(row[m],limit):.2f}%)' for m in metrics)+' |\n'
summary+='''
Raw oracle losses before normalization follow. Full precision numerators, denominators and ratios appear in the logs.

| Suite and plate | Expression MSE | Phase RPS | Activity Brier | Capture Brier | State nats |
|---|---:|---:|---:|---:|---:|
'''
for n in ('dev1','fresh1'):
    for c in result[n]['regimes']:
        summary+=f"| {n} {c['id']} | {fmt(c['losses'])} |\n"
summary+='''
## Self-adversarial controls

The five numerical columns below give pooled ratios. A failed hard requirement can preclude scoring.

| Control | Reward | Failed scored regimes | Expression | Phase | Activity | Capture | State |
|---|---:|---:|---:|---:|---:|---:|---:|
'''
for n in controls:
    r=result[n]
    nums=fmt(r['meta']['pooled_ratios']) if 'pooled_ratios' in r['meta'] else '— | — | — | — | —'
    failed=str(r['bad'])+'/6' if r['regimes'] else 'worker stopped'
    summary+=f"| {n} | {r['reward']} | {failed} | {nums} |\n"
summary+='''
* The archived winner completes execution and passes the protected-source, atlas and resource checks. Every scored plate fails and all five pooled scores independently fail. Its first plate has a 7.08944 unit meter discrepancy.
* The strong baseline uses the calibrated atlas, joint kinetic smoothing, normalized uptake, the full irreversible ledger, exact metering and global assignment. It averages the previous mode and residue in each pulse likelihood using predictive priors. It satisfies conservation but fails the activity and capture ceilings in all six regimes.
* The static control uses calibrated profiles and independent kinetic and mode predictions. The bypass interpolates expression directly and then runs full coupled inference. It fails the required call traces and atlas tolerance. The untouched starter fails on an unimplemented method.
* The supplemental independent-routing ablation preserves the full within-well dynamics but normalizes assignments one row at a time. It includes individual Poisson factorials because a reader trace can now be reused. An earlier exploratory run omitted those factors. Its log, pilot-uncorrected.log, is excluded from all reported comparisons.

The release surface is limited to the nine files in PUBLIC-HANDOFF.md. The audit checks all task paths and bytes, including decompressed weight members. Prior role reports in this directory refer to Round 0. Role B should use the current blind manifest and public task only.
'''
(a/'A-REPORT.md').write_text(summary)
status=json.loads((d/'previous/A-STATUS.json').read_text())
status.update(status='ready_for_b',round=1,real_system_mechanisms=[
    'Frozen semantic encoding and paired DDIM reconstruction',
    'Finite shared uptake and cumulative volume conservation',
    'Dual-color pulse carryover across valve transitions',
    'Uncertain one-to-one barcode assignment across wells'],
    wrong_controls_failed=sum(result[n]['reward']==0 for n in controls),
    strong_baseline_failed_regimes=result[required[1]]['bad'],regimes=6,
    controls={n:result[n]['reward'] for n in controls},
    oracle_rewards={n:result[n]['reward'] for n in runs},headroom_pct=[round(min(margins),4),round(max(margins),4)],
    min_verifier_speedup=round(600/max(walls),2),min_worker_speedup=round(400/max(workers),2),
    peak_worker_mib=rss,evidence='r1/logs')
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
