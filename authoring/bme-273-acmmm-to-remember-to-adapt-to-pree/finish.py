"""Verify all recorded Docker results before emitting the Round 1 handoff."""
import sys, subprocess, json
from round1.stats import a,d,task,pool,worst,controls,refs,read,values,failed,margin

if not __debug__:
    raise RuntimeError("Assertions required")
subprocess.run([sys.executable,'-B',a/'audit.py'],check=True)
src=json.loads((a/'seed_spec.json').read_text())
repo=(a/'upstream-repo').resolve()
head=subprocess.check_output(['git','-c',f'safe.directory={repo}','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
assert head==src['head_sha']
for key in ('regimes','pooled'):
    assert read('recorded')['metrics'][key]==read('replay')['metrics'][key]
assert read('replay')['reward']==read('recorded')['reward']==1
results={k:read(k) for k in refs+controls}
for name,r in results.items():
    assert r['counts']['total']==len(r['cases'])==22
    assert r['container_peak_bytes']<=3*1024**3
    assert r['metrics']['memory_mib']['total_peak_mib']<=3072
    assert r['reward']==float(name in refs)
    assert all(c['passed'] for c in r['cases'][:3])
    if name=='nop':
        assert 'NotImplementedError' in str(r)
        continue
    assert r['cases'][3]['passed'] and r['cases'][-1]['passed']
    assert len(r['metrics']['regimes'])==12
    assert all(v['n_pairs']==288 for v in r['metrics']['regimes'].values())
    assert r['elapsed_sec']<=600
    if name in controls:
        assert failed(r)
        continue
    assert r['elapsed_sec']<=150 and all(c['passed'] for c in r['cases'])
    assert not any(v['guard_failures'] for v in r['metrics']['regimes'].values())
    assert all(15<=x<=24 for x in margin(r).values()),(name,margin(r))
for label in ['dev','unseen']:
    one,two=read(label+'1'),read(label+'2')
    for k in ['regimes','pooled']:
        assert one['metrics'][k]==two['metrics'][k]
    assert one['cases'][3]==two['cases'][3]
assert read('dev1')['metrics']['pooled']!=read('unseen1')['metrics']['pooled']
strong=read('strong_competent_baseline')
assert len(failed(strong))>=4
assert all(v['motion']>worst['motion'] and v['spectrum']>worst['spectrum'] for v in strong['metrics']['regimes'].values())
assert not any(v['guard_failures'] for v in strong['metrics']['regimes'].values())
assert sum(v['guard_failures'] for v in read('r0_winner')['metrics']['regimes'].values())==298
assert all(strong['metrics']['pooled'][k]<=pool[k] for k in ('gain','light','noise'))
peak=max(read(k)['elapsed_sec'] for k in refs)
rss=max(read(k)['metrics']['memory_mib']['total_peak_mib'] for k in refs)
margins={k:{n:round(x,5) for n,x in margin(read(k+'1')).items()} for k in ['dev','unseen']}
status=dict(status='ready_for_b',round=1,task_id=a.name,subdomain='T08_BSWS',stack='neuro-signal',
    gpu_required=False,repo_url=src['repo_url'],commit_sha=head,
    real_system_mechanisms=['Causal paired rPPG calibration with immutable continual student and teacher',
      'Fisher-protected updates with spatial crop gradient alignment',
      'Preview tile corruption, recurrent and transient local motion, signed RGB noise covariance',
      'Blind optical transfer with dual pooled and regime budgets and per-pair guard'],
    wrong_controls_failed=len(controls),control_rewards={n:read(n)['reward'] for n in controls},
    strong_baseline_failed_regimes=len(failed(strong)),
    strong_baseline_regimes_over_multiple_caps=sum(sum(v[k]>c for k,c in worst.items())>=2 for v in strong['metrics']['regimes'].values()),
    r0_archive_replay=1.0,r0_exact_metric_match=True,r0_winner_failed_regimes=len(failed(read('r0_winner'))),
    docker_oracle_rewards={k:read(k)['reward'] for k in refs},cases_per_run=22,pairs_per_run=3456,
    gain_guard_violations=0,deterministic_repeats=True,unseen_seed_only_resampling=True,
    peak_verifier_seconds=peak,peak_combined_rss_mib=rss,runtime_headroom_x=round(600/peak,3),
    headroom_percent=margins,fresh_stress_headroom_percent=[min(margins['unseen'].values()),max(margins['unseen'].values())])
report=(a/'architecture.md').read_text()
report+=f"""
## Measured gate

All four full reference runs scored 1.0 on 22 of 22 checks. Each run scored 3,456 pairs with zero gain violations. Both repetitions match exactly on every pooled and regime value within their seed set. Slowest verifier time was {peak:.3f} s of 600 s ({600/peak:.2f}× headroom). Peak summed RSS was {rss:.2f} MiB of 3,072 MiB. Runtime is measured by the verifier, excluding container startup, installation and smoke.

| Run | Reward | Passed | Seconds | Summed RSS MiB | Failed scored regimes |
|---|---:|---:|---:|---:|---:|
"""
for n,r in results.items():
    count=len(failed(r)) if n!='nop' else 'hook exception'
    report+=f"| {n} | {r['reward']} | {r['counts']['pass']}/22 | {r['elapsed_sec']:.3f} | {r['metrics']['memory_mib']['total_peak_mib']:.2f} | {count} |\n"
report+="""
### Continuous limits

Headroom is 100 × (1 − loss / ceiling). The regime columns report the largest of the 12 regime means for that loss, including the gain adjustment where applicable. Guards and resource limits are separate. Figures are displayed rounded. The gate uses unrounded values.

| Axis | Limit | Dev | Binding | Margin | Fresh | Binding | Margin |
|---|---:|---:|---|---:|---:|---|---:|
"""
for (k,c,v,r),(_,_,w,s) in zip(values(read('dev1')),values(read('unseen1'))):
    report+=f'| {k} | {c} | {v:.7f} | {r} | {100*(1-v/c):.3f}% | {w:.7f} | {s} | {100*(1-w/c):.3f}% |\n'
report+="""
### Pooled control evidence

| Run | Gain | Light | Motion | Noise | Spectrum | Guard violations |
|---|---:|---:|---:|---:|---:|---:|
"""
for n in ['replay']+controls[:-1]:
    m=read(n)['metrics']
    report+='| '+('archive replay' if n=='replay' else n)+' | '+' | '.join(f"{m['pooled'][k]:.7f}" for k in pool)+' | '+str(sum(v['guard_failures'] for v in m['regimes'].values()))+' |\n'
report+="""
### Where the previous winner and upgraded control fail

G stands for adjusted gain, L for light, M for motion, N for detector noise, S for spectral distance and guard for a per-pair violation. Both controls completed all streams. The values next to the failure lists give motion loss in pulse RMS units.

| Regime | Winner failures | Winner motion | Strong failures | Strong motion |
|---|---|---:|---|---:|
"""
for rid in strong['metrics']['regimes']:
    report+='| '+rid
    for n in controls[:2]:
        v=read(n)['metrics']['regimes'][rid]
        keys=[letter for letter,(k,c) in zip('GLMNS',worst.items()) if v[k]>c]
        if v['guard_failures']: keys.append('guard')
        report+=f" | {', '.join(keys) or 'pass'} | {v['motion']:.6f}"
    report+=' |\n'
report+="""
### Evidence and scope

The private directory round1/ contains recorded.json from the original trial, replay.json from the archived replay, each final result and stderr log, the frozen task SHA-256 manifest, independent seed pair and seed-only replication script. The old trial trajectory digest is in trajectory.sha256. The sealed verifier is in repair/r1-sealed/. The Docker wrapper checks reward.txt against results.json before recording each result. No private fixture or solver is included in the environment. The repeated fresh result is one independently drawn validation suite. Performance on arbitrary future draws is unmeasured. This handoff records manual Docker runs and a Harbor schema check. Independent Harbor execution belongs to the next review.
"""
(a/'A-REPORT.md').write_text(report)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
print('ready_for_b',peak,rss,margins)
