from validate import *
check()
assert (d/'prevalidation.sha256').read_bytes()==(a/'task.sha256').read_bytes()
assert 'Scans checked 96' in (d/'audit.log').read_text()
seed=int((d/'heldout').read_text())
runs={name:read(name) for name in ('oracle_dev','oracle_dev2','oracle_fresh','oracle_fresh2')}
ctrl={name:read(name) for name in ('r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop','uncorrelated_readout','low_ridge','high_ridge')}
def row(*args):
    return '| '+' | '.join(map(str,args))+' |\n'
s=(d/'intro.md').read_text()
s+=f'''
## Frozen measurements

The final development base is 28103490 and the new validation base is {seed}. Headroom is 100 × (1 − error / upper limit). The margin band applies to the 35 continuous comparisons. Execution budgets and physical safety bounds are separate gates. Repeated scores are identical at full precision and the repeated scan has zero maximum field and coefficient differences.

| Run | Passed | Reward | Wall seconds | 540 s budget factor | Peak MiB | Min headroom | Max headroom |
|---|---:|---:|---:|---:|---:|---:|---:|
'''
for n,r in runs.items():
    s+=row(n,r['counts']['pass'],r['reward'],r['elapsed_sec'],f"{540/r['elapsed_sec']:.2f}×",r['peak_memory_mib']['total'],f'{min(margins(r)):.2f}%',f'{max(margins(r)):.2f}%')
s+='''
| Population | Axis | Ceiling | Dev error | Dev headroom | Fresh error | Fresh headroom |
|---|---|---:|---:|---:|---:|---:|
'''
for k,limits_row in limits.items():
    for ax,lim in zip(constants['AXES'],limits_row):
        vals=[]
        for r in (runs['oracle_dev'],runs['oracle_fresh']):
            val=r['scores'][k][ax]
            vals.extend([f'{val:.6f}', f'{100*(1-val/lim):.2f}%'])
        s+=row(k,ax,lim,*vals)
s+='''
## Docker controls

All controls used the frozen development scan suite. Counts include a failed regime only if all scans in that regime completed and a numerical ceiling failed. The table shows pooled errors.

| Control | Reward | Passed | Failed regimes | Field | Multicoil | Ghost | Detail | Noise gain | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
'''
for n,r in ctrl.items():
    sc=list(r['scores'].get('Pooled',{}).values())
    vals=[f'{v:.6f}' for v in sc] if sc else ['—']*5
    s+=row(n,r['reward'],str(r['counts']['pass'])+'/46',len(regimes(r)) if sc else '—',*vals,r['elapsed_sec'])
s+='''
The archived Harbor trial ending in e48gVDx scored 1.0. The original agent event log contains fourteen successful workspace-edit commands. The recovery script extracts those edits in sequence. The replay helper rebuilds both modules from the archived starter and verifies byte equality. The checksums in r2/replay.log identify the actual files copied by the Docker harness. No adapter or parameter changes are applied. The winner completes the suite, the independent invocation probe, and the repeat. The calibration quality failures alone suffice to reject it.

The strong control estimates the odd-echo affine phase and spatial field per shot. It fits robust channel gains and two complex components per fold at both echoes, then estimates a transient affine bias using circular pilot residuals. It uses the same dwell and covariance-aware kernel design as the reference. It passes the worker, physical and integration gates. The decoupled control uses the navigator as the imaging field while retaining the folded pilot gain fit. The standalone control runs the complete reference algorithm from a different module and leaves the required calibration class untouched. All its numerical scores match the oracle. Only the integration probe rejects it. The no-op leaves both starter stubs untouched.

The extra controls retain the joint estimator. One omits only readout correlation. The other two change only the noise penalty by factors of 0.15 and 7. Lowering the penalty improves pooled detail but crosses all seven noise limits. Raising it reduces pooled noise but breaks signal, exterior and detail limits. Omitting readout correlation passes all 35 score comparisons but violates the individual sample cap.

| Control | Failed pooled metrics | Additional failed gates |
|---|---|---|
'''
for n,r in ctrl.items():
    bad=[c for c in r['cases'] if not c['passed']]
    p=[c['name'][7:] for c in bad if c['family']=='pooled_slas' and 'metrics' in c]
    gates=[c['name'] for c in bad if not c['family'].startswith('regime_') and c['family']!='pooled_slas']
    s+=row(n,', '.join(p) or '—',', '.join(gates) or '—')
s+='''

| Regime | Winner failed scores | Strong baseline failed scores |
|---|---|---|
'''
for k in limits:
    if k=='Pooled':continue
    misses=[]
    for n in ('r1_winner','strong_competent_baseline'):
        misses.append(', '.join(c['name'][len(k)+1:] for c in ctrl[n]['cases'] if c['family']=='regime_'+k and not c['passed']))
    s+=row(k,*misses)
s+='''
## Verification and reproducibility

The private audits cross-check all 96 scan geometries in each suite, masks, time ranges, gain gauge, sensitivity normalization and covariance definiteness. Representative scans from every family also undergo explicit Fourier simulation and an independent comparison against the stationary innovation filter. Additional checks cover the two pilot signs, navigator phase, dense normal equations, duplicate-tap cancellation and overload. An initial diagnostic required bitwise zero on a cancelling pair. The fresh run exposed floating-point roundoff in the direct covariance contraction. The final audit uses 1e−13 absolute tolerance for that zero-variance identity. The observed residual variances were zero and 3.33 × 10⁻¹⁶. No production score or threshold changed. PUBLIC-HANDOFF.md contains nine public hashes. task.sha256 covers all thirteen task files and matches the prevalidation snapshot. The public build contains a single noiseless shape check. All receipts and control implementations are outside the build context.

From the authoring directory, use `python3 -B r2/validate.py` for the archived verdicts or `r2/run_all` to rebuild and rerun. The harness uses the specified ARM64 image tag, two CPUs, four thread limits set to two, a 3 GiB cgroup, no network, automatic removal and a cleanup trap. The suite limit is measured through shutdown, inside the outer 600 second verifier budget. This is a numerical integration test with a process boundary. It does not isolate malicious root code. The Docker runs are local Role A evidence. Independent blind verification and a new solver trial are pending.
'''
(a/'A-REPORT.md').write_text(s)
status=json.loads((d/'previous/A-STATUS.json').read_text())
status.update(status='ready_for_b',round=2,regimes=6,scans=96,score_limits=35,
    real_system_mechanisms=['Transient frequency shift and shared bipolar phase','Folded dual-echo coil calibration with latent magnetization and channel drift','Pose and dwell dependent multichannel encoding','Clipped local complex filtering under spatiotemporal noise covariance','Cartesian sensitivity encoding and CG with exterior and gradient assessment'],
    validation_base=seed,development_base=28103490,
    wrong_controls_failed=sum(r['reward']==0 for r in ctrl.values()),
    strong_baseline_failed_regimes=len(regimes(ctrl['strong_competent_baseline'])),
    controls={n:dict(reward=r['reward'],failed_scored_regimes=len(regimes(r)) if r['scores'] else None,checks_passed=r['counts']['pass']) for n,r in ctrl.items()},
    oracle={n:dict(reward=r['reward'],elapsed_sec=r['elapsed_sec'],min_margin_pct=round(min(margins(r)),3),max_margin_pct=round(max(margins(r)),3)) for n,r in runs.items()},
    minimum_runtime_factor=round(540/max(r['elapsed_sec'] for r in runs.values()),2))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
