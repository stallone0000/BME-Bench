from pathlib import Path
import sys,json
a=Path(__file__).resolve().parent.parent
d=a/'r2/v2'
def result(dir):
    r=json.loads((dir/'results.json').read_text())
    assert float((dir/'reward.txt').read_text())==r['reward']
    return r
original=result(a/'r2/original')
assert original['metrics']==result(Path(sys.argv[1])/'verifier')['metrics'] and original['reward']==1
oracles=['dev1','dev2','validation1','validation2']
controls=['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
runs={k:result(d/k) for k in oracles+controls}
def regions(r):
    return sum(not v['passed'] for k,v in r['families'].items() if k.startswith('regime_'))
def failed(r):
    return [c['name'] for c in r['cases'] if not c['passed']]
def timings(k):
    return int((d/k/'ms').read_text())/1000
for k,r in runs.items():
    assert r['counts']['total']==57 and r['reward']==int(k in oracles)
    assert r['cases'][19]['detail']['processed']==3072
    if k in oracles: assert timings(k)<=150
    if k in controls[:3]: assert regions(r)==4 and all(x['passed'] for x in r['cases'][:27])
assert len(failed(runs['r1_winner']))==30
assert failed(runs['standalone_bypass'])==['policy_goal_sensitivity']
for k in ['dev','validation']:
    r,s=runs[k+'1'],runs[k+'2']
    assert r['metrics']==s['metrics']
    assert r['cases'][23:26]==s['cases'][23:26]
times=[timings(k) for k in oracles]
hr=[100*(1-x['detail']['value']/x['detail']['ceiling']) for k in oracles for x in runs[k]['cases'][27:]]
assert min(hr)>=15 and max(hr)<=24
report=(a/'r2/introduction.md').read_text()
report+='''
## Frozen Docker verification

The final manifest and logs are under r2/v2. After freezing, the new master seed 1185192796 was drawn independently. Only the master seed differs in the validation tests. Seeds now select both movies and order. The audit verified 6,144 distinct scored seeds across the two panels, 192 movies per regime, cut and spacing combination per panel, all 30 contract limits, file identity and anonymous packaging. Each pooled ceiling is strictly below the mean of its four regime ceilings. Exact-track, longitudinal offset and uniform-probability tests also passed.

All runs used the requested ARM64 image tag, two CPUs, the four thread caps at two, a 3 GiB cgroup and no network. Each oracle pair swapped CPU pairs 5,6 and 15,16 for its repeat. Seconds include the full test.sh wall time including startup and probing. Memory is the sum of peak resident sizes reported by the verifier. Timing is load dependent. Each run committed and replayed all 3,072 movies.

| Run | Reward | Passed | Failed regimes | Seconds | Peak MiB | ADE | Landing | Advance | Velocity | Acceleration | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
'''
for k,r in runs.items():
    report+=f"| {k} | {r['reward']} | {r['counts']['pass']}/57 | {regions(r)} | {timings(k):.3f} | {r['memory_mib']['total_vmhwm']} | "+' | '.join(f'{v:.5f}' for v in r['metrics']['pooled'].values())+' |\n'
report+=f"""
The oracle scored 1.0 four times. Repeats reproduced every reported metric and replay and motion maximum exactly. Margin is 100 × (1 − value/ceiling). Score margins across the two panels span {min(hr):.2f}–{max(hr):.2f} percent. The slowest oracle has {600/max(times):.2f}× runtime headroom against the unchanged 600 second limit. The narrowest margins are close to the requested floor. Additional independent draws can change these empirical margins.

* r1_winner passed every non-score check and missed all 30 score limits.
* strong_competent_baseline uses the reference pose estimator and policy, trimmed sensor contrasts, nonlinear force interactions and an autoregressive fit with iteratively reweighted least squares. It uses a soft estimate from filtered thrust in place of a fitted switching threshold. It passed all 27 non-score checks and missed {len(failed(runs['strong_competent_baseline']))} score limits across all four regimes.
* decoupled_or_static forecasts angular progress under preload with a rigid center and no online wrist adaptation. It missed {len(failed(runs['decoupled_or_static']))} score checks.
* standalone_bypass uses the full online estimator and its own cached plan. It matched the oracle numerically but failed the matched-state goal change test alone.
* nop left the starter unchanged. Both edit checks, both sensitivities and all 30 limits failed.

## All continuous scores

| Scope and cost | Ceiling | Development | Margin % | Fresh | Margin % | Previous winner | Adaptive baseline |
|---|---:|---:|---:|---:|---:|---:|---:|
"""
for x,y,w,b in zip(*(runs[k]['cases'][27:] for k in ['dev1','validation1',*controls[:2]])):
    assert x['name']==y['name']==w['name']==b['name']
    r,s=x['detail'],y['detail']
    report+=f"| {x['name']} | {r['ceiling']:.4f} | {r['value']:.6f} | {r['headroom_pct']:.2f} | {s['value']:.6f} | {s['headroom_pct']:.2f} | {w['detail']['value']:.6f} | {b['detail']['value']:.6f} |\n"
report+="""
The run launcher takes a candidate directory name or oracle and a fresh output directory relative to r2. The validation suite is selected with TESTS_DIR pointing to r2/v2/validation. The launcher enforces thread caps, timeout and cleanup. The final image was removed after testing. Rebuild from the task environment with tag bmebench-a-bme-294-miccai-sutureformer-learning-surgi:r2 for additional runs. The v1 folder and calibration runs are historical diagnostics.
"""
(a/'A-REPORT.md').write_text(report)
status=json.loads((a/'r2/old/A-STATUS.json').read_text())
status.update(status='ready_for_b',round=2,real_system_mechanisms=[
    'Endoscopic pose and moving tissue registration under occlusion',
    'Fixture-specific angular and lateral preload response',
    'Dynamometer calibration and hysteretic wrist contact under noisy live loads',
    'Causal action commitment, independent soft direction replay and paired pooled and regime limits'],
    controls={k:runs[k]['reward'] for k in controls},oracle_rewards=[runs[k]['reward'] for k in oracles],
    oracle_seconds=times,headroom_percent=[min(hr),max(hr)],min_runtime_multiple=600/max(times),
    runtime_reference='Complete test.sh with two CPUs, 600 second timeout',evidence='r2/v2/',
    dev_seed=714592031,validation_seed=1185192796,archived_replay=original['reward'],checks=57)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
