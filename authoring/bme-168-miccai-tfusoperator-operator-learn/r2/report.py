from check_results import *
name=sys.argv[1]
verify(name)
seed=int((r/(name+'.seed')).read_text())
summary=lambda label:read(label)['summary']
hrs=[hr for label in oracles for _,hr in margins(label)]
slowest=max(map(wall,oracles))
regimes=['Oblique','Shadow','Memory','Dropout']
head=(r/'report_head.md').read_text()
history=(r/'history.md').read_text()
out=[head,history]
def add(s):
    out.append(s+'\n')
add(f'''The final task and control suite are recorded in r2/{name}-manifest.json and r2/control-manifest.txt. The fresh root {seed} was drawn after the final task snapshot. For validation only the private MASTER_SEED changes in the container. The oracle receives no identifier. The installed solution and all control workspaces are fresh for each run. The evidence in r2/ comprises one JSON result and one timing and reward log per label. See r2/trial.sh and r2/run_matrix.sh. Full numeric precision is used by the checks.

| Run | Reward | Checks passed | Sessions | Wall s | Worker MiB | Cgroup MiB |
|---|---:|---:|---:|---:|---:|---:|''')
for label in ['archived']+oracles+controls:
    s=summary(label)
    counts=read(label)['counts']
    add(f"| {label} | {reward(label):.1f} | {counts['pass']}/{counts['total']} | {s['completed_sessions']} | {wall(label):.3f} | {s['peak_rss_mib']:.1f} | {memory(label):.1f} |")
add(f'''
Slowest oracle wall time was {slowest:.3f} seconds including Python startup, the grader, primary worker and replay. This gives {540/slowest:.2f}× against 540 seconds and {600/slowest:.2f}× against the 600 second task budget. The monitor observed no child processes. Both roots reproduced their entire stream of D, A and pressure bytes as well as all losses on a second run.

| Seed | SHA-256 of primary responses, identical in both runs | Maximum relative peak error |
|---|---|---:|''')
for lab,seed0 in [('dev1',86233174),('fresh1',seed)]:
    add(f"| {seed0} | {summary(lab)['response_sha256']} | {summary(lab)['max_peak_rel_err']:.5f} |")
add(f'''
## All 30 locks

Percent margin is 100 × (1 − value / ceiling). Across the four runs all 30 per-suite margins were in [{min(hrs):.3f}%, {max(hrs):.3f}%]. Each row below shows the development and unseen validation losses and both margins.

| Condition | Loss | Ceiling | Dev | Fresh | Dev % | Fresh % |
|---|---|---:|---:|---:|---:|---:|''')
rows=lambda lab:[x for x in read(lab)['cases'] if 'value' in x]
for d,f in zip(rows('dev1'),rows('fresh1')):
    k,m=d['id'].split('.')
    add(f"| {k.replace('regime_','').title()} | {m} | {d['ceiling']:.6f} | {d['value']:.7f} | {f['value']:.7f} | {d['headroom_pct']:.2f} | {f['headroom_pct']:.2f} |")
add('''
## Control failure evidence

The recovered winner passed 72/72 archived cases with all 42 original full-precision losses and the peak diagnostic reproduced. The same four file digests were used for Round 2. The four numerical controls passed workspace, geometry, carrier, synthesis, bounds, replay, clean exit and resource checks. For catastrophic tracking errors the verifier may terminate at 64 total sessions if **every** regime has already spent its entire tracking budget. The resulting lower bound divides each partial sum by 76, as if every unobserved session had zero error. The table distinguishes the observed prefix mean from this lower bound.

| Estimator | Regime | Sessions observed | Commission mean | Tracking mean | Tracking lower bound | Limit |
|---|---|---:|---:|---:|---:|---:|''')
for lab in controls[:4]:
    s=summary(lab)
    for i,k in enumerate(regimes):
        n=s.get('prefix_counts',{}).get(k,76)
        val=(s.get('regime_means') or s.get('prefix_means'))[k]
        low=s.get('tracking_lower_bound',{}).get(k,val[1])
        lim=rows('dev1')[i*6+1]['ceiling']
        assert low>lim,(lab,k)
        add(f"| {lab} | {k} | {n} | {val[0]:.6f} | {val[1]:.6f} | {low:.6f} | {lim:.6f} |")
add('''
| Full estimator | Commission | Tracking | Peak | Field | Half-max | Thermal |
|---|---:|---:|---:|---:|---:|---:|''')
for lab in ['dev1','strong_competent_baseline','local_unwrap']:
    add('| '+lab+' | '+' | '.join(f'{x:.7f}' for x in summary(lab)['pooled_means'].values())+' |')
bypass=next(x['detail'] for x in read('standalone_bypass')['cases'] if x['id']=='invariants.carriers_max_err')
add(f'''
The analytic shortcut failed the carrier check on the first phantom ({bypass.replace(' <= ', ' > ')}). The untouched workspace raised NotImplementedError at frames. Neither contributes numerical accuracy scores.

## Handoff

The requested image tag was removed after validation. See r2/cleanup.log. The public digest list in PUBLIC-HANDOFF.md contains only the 15 agent-facing artifacts. r2/audit.py checks the source identity, marker prefixes, immutable digests, table values and the task-wide anonymity scan including the binary bank. r2/check_results.py checks the receipts and frozen task against the manifest. B and C reports on disk refer to Round 1. Round 2 is ready for independent Role B review.
''')
(a/'A-REPORT.md').write_text(''.join(out))
status=json.loads((a/'r1/A-STATUS.json').read_text())
status.pop('r0_reproduction',None)
status.update(status='ready_for_b',round=2,sessions=304,epochs=9,regimes=4,continuous_checks=30,
    oracle_rewards={lab:reward(lab) for lab in oracles},dev_seed=86233174,validation_seed=seed,
    headroom_pct=[round(min(hrs),4),round(max(hrs),4)],slowest_wall_seconds=slowest,
    runtime_factor=round(540/slowest,3),task_timeout_factor=round(600/slowest,3),
    wrong_controls_failed=len(controls),strong_baseline_failed_regimes=4,controls={lab:reward(lab) for lab in controls},
    r1_reproduction=1.,r1_reproduced_metrics=42,real_system_mechanisms=[
        'Frozen dual-volume neural field operator and coherent synthesis',
        'Magnitude-only commissioning with corrupted asynchronous scans',
        'Two-rate viscoelastic motion and wrapped differential optical paths',
        'Conservative 3D thermal transport and delayed controller feedback'],
    evidence='r2/',contract_sha256=read(name+'-manifest')['environment/CONTRACT.md'],
    verifier_sha256=read(name+'-manifest')['tests/verify.py'],manifest='r2/'+name+'-manifest.json')
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
