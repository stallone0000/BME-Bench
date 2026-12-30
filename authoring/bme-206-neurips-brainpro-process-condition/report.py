"""Validate the release gates and generate both private handoff records."""
from scores import read,margins
from pathlib import Path
import json,re,subprocess
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
fresh=(a/'holdout.seed').read_text().strip()
subprocess.run(['sha256sum','--quiet','-c',str(a/'frozen.sha256')],cwd=t,check=True)
subprocess.run(['sha256sum','--quiet','-c','controls.sha256'],cwd=a,check=True)
assert (a/'audit.log').read_text().count('PASS ')==12
def get(name,suite='dev',run=1):
    f=a/'gates'/f'{name}-{suite}-{run}.log'
    r=read(f)
    r['wall']=int(re.search(r'^wall_seconds (\d+)',f.read_text(),re.M)[1])
    assert r['reward']==float(re.search(r'^reward (.+)',f.read_text(),re.M)[1])
    assert r['reward']==float(name=='oracle')
    assert r['families']['frozen_integrity']['passed']
    assert r['peak_rss_mib']<3072 and r['wall']<580
    for row in r['regimes'].values():
        assert not row['error']
        if row['early_stopped']:
            assert not any(row['axis_pass'].values())
    return r
runs=[get('oracle',s,k) for s in ['dev',fresh] for k in (1,2)]
dev,_,val,_=runs
for a1,a2 in [runs[:2],runs[2:]]:
    for key in ('regimes','pooled_scores','worst_regime_scores'):
        assert a1[key]==a2[key]
for r in runs:
    assert r['sessions_run']==240 and r['counts']['pass']==40 and not r['early_stopped_any']
    assert r['wall']+1<=580/4
    for lock in ['pooled','regime']:
        for axis,bound in r['ceilings_'+lock].items():
            value=r['pooled_scores' if lock=='pooled' else 'worst_regime_scores'][axis]
            assert .15 <= 1-value/bound <= .24
names=['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
controls=[get(name) for name in names]
for r in controls[:3]:
    assert all(r['families'][k]['passed'] for k in ('calibration_adjoint','interface_replay_causality'))
    assert len(r['regimes'])==12 and all(not v['passed'] for v in r['regimes'].values())
for r in controls[3:]:
    assert r['families']['calibration_adjoint']['fail']==6
assert all(not any(v['axis_pass'].values()) for v in controls[0]['regimes'].values())
strong=controls[1]
assert strong['sessions_run']==240 and all(not v['axis_pass']['rebound'] for v in strong['regimes'].values())
multiple=sum(sum(not b for b in v['axis_pass'].values())>=2 for v in strong['regimes'].values())
m=margins(dev)+margins(val)
factor=580/(1+max(r['wall'] for r in runs))
status=dict(status='ready_for_b',round=2,task_id=a.name,subdomain='T01_BSP',stack='neuro-signal',gpu_required=False,
    repo_url='https://github.com/yi-ding-cs/brainpro',commit_sha='776d73efa7718c2bd6675581dbcbb7f04870596d',
    real_system_mechanisms=['Switched differential EEG routing on the buffered source clock','Direct strain coupled to delayed contact rebound and live DC feedback','Masked per-frame reconstruction with immutable commits and two spatial resolutions'],
    oracle_dev_rewards=[r['reward'] for r in runs[:2]],oracle_validation_rewards=[r['reward'] for r in runs[2:]],
    deterministic_regime_scores=True,dev_seed=72819154,validation_seed=int(fresh),sessions_per_suite=240,
    oracle_wall_seconds=[r['wall'] for r in runs],headroom_pct=[min(m),max(m)],minimum_runtime_factor=round(factor,3),
    wrong_controls_failed=5,control_rewards=dict(zip(names,[r['reward'] for r in controls])),
    strong_baseline_failed_regimes=12,strong_baseline_multiple_axis_failed_regimes=multiple,r1_winner_reward=0.0,r1_winner_failed_regimes=12)
report=f'''# Role A engineering report, Round 2

**Ready for independent Role B grading.** Four oracle runs passed. All five controls failed. The old winner and the new full-covariance control each failed in 12 of 12 regimes. These are measured engineering controls. No new blind solver trial has been run.

## Task and provenance

The ARM64 CPU task remains one live reconstruction problem in T01_BSP, neuro-signal. The local upstream checkout is pinned at 776d73efa7718c2bd6675581dbcbb7f04870596d. PROVENANCE.md maps the manuscript and source. The original institutional license is retained with its non-commercial restriction. The benchmark runs the actual channel and region mapping, cue-based bank pairing, MaskedWindow, regional reconstruction loss, and nonlinear spatial forward pass. There are no patient recordings. The switched recorder and its limits are synthetic engineering extensions.

The solver must distinguish immediate cable pickup from the subsequent electrode response while the reference changes and feedback persists through missing packets. Each 20-sample output commits before the next callback. The first two buffered samples use the new route. The motion state and DC loop couple across frames. Only current metadata are supplied. architecture.md describes the method and pilot history. Public smoke covers two artificial packets.

## Reproducibility

Round 1 B-REPORT.md was read before editing and retained in round1. The winner was recovered from the recorded file writes, restore and final patch of trial PscQb69. The extraction script lives with its two unchanged Python files in a-controls/r1_winner. winner_check.log records the original 1.0 reward, file hashes and the match against the last listing of 115 reconstruction lines and 23 spatial lines before the comment-only patch. The old signature and frozen prefix still work.

The release image was built as bmebench-a-{a.name}:r2. Each isolated run used --rm, two cores, a 3 GiB container cap, all four requested thread limits at two, and disabled networking. verify.sh installs the candidate and runs tests/test.sh. The validation driver changes only MASTER_SEED in a temporary copy. Development used 72819154. Validation used {fresh}, drawn after the final freeze. Both suites cover 12 regimes of 20 sessions each. Repeats agree exactly on the 72 individual regime scores and both aggregate vectors for each suite. The replay and causality checks passed.

The gate logs are in gates. frozen.sha256 covers every task file. controls.sha256 covers the private control sources. public.py checks the license, anonymity list, resource declarations and contract ceilings. audit.log records 12 successful independent algebra checks and public smoke. report.py checks all release conditions against the measured logs. No pilot run is counted.

| Oracle run | Reward | Checks | Grader s | Shell s | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|
'''
for label,r in zip(['Dev 1','Dev 2','Fresh 1','Fresh 2'],runs):
    report+=f"| {label} | 1.0 | 40/40 | {r['elapsed_sec']} | {r['wall']} | {r['peak_rss_mib']} |\n"
report+=f'''
Conservative runtime margin is {factor:.2f}× using the 580 s guard divided by the slowest shell time plus one second for timer resolution. The outer verifier allocation is 600 s. Continuous margin is 100 × (1 − score / limit). The observed range was {min(m):.3f}% to {max(m):.3f}% across both suites and all 12 pooled or worst-regime limits. All decisions use unrounded scores.

| Axis | Lock | Limit | Dev RMS | Margin | Fresh RMS | Margin |
|---|---|---:|---:|---:|---:|---:|
'''
for axis in dev['pooled_scores']:
    for label,key,limit in [('Pool','pooled_scores','ceilings_pooled'),('Worst','worst_regime_scores','ceilings_regime')]:
        b=dev[limit][axis]
        d,v=dev[key][axis],val[key][axis]
        report+=f'| {axis} | {label} | {b} | {d:.6f} | {100*(1-d/b):.2f}% | {v:.6f} | {100*(1-v/b):.2f}% |\n'
report+='''
## Adversarial controls

| Control | Reward | Sessions | Grader s | Failed regimes | Pooled RMS in contract order |
|---|---:|---:|---:|---:|---|
'''
for name,r in zip(names,controls):
    pooled=' / '.join(f'{v:.4f}' for v in r['pooled_scores'].values()) or 'Calibration rejection'
    if r['early_stopped_any']: pooled='Lower bounds '+pooled
    report+=f"| {name} | 0.0 | {r['sessions_run']} | {r['elapsed_sec']} | {'12/12' if r['regimes'] else '—'} | {pooled} |\n"
report+=f'''
* The archived winner passed calibration, shape, read-only and replay checks. In every regime even assigning zero error to every remaining session could no longer save any of its six metrics. All early exits obeyed the published lower-bound rule.
* The strong control fits the current motion transient and models the correct marginal variance of subsequent recoil, treating the two disturbances as independent. It retains the joint servo and source covariance, robust tap tracking, reference switching, delay model and endpoint correction. Rebound failed in every regime, with multiple violations in {multiple}. Its pooled slow, increment and seam scores passed.
* The packet-local MAP control keeps pilot tracking and solves the current switched system with both sources of mechanical pickup, a phase-correlated rhythm prior and diffuse offsets. It loses the cross-frame posterior.
* The standalone weighted pseudoinverse and smoothing decoder uses a fine-electrode-only wrapper. Its standalone test and public smoke succeeded. It failed all six basis tests because it bypasses the grouped map. The untouched starter failed those tests with NotImplementedError.

The reported causal checks apply at the packet boundary. This verifier runs submissions in-process and relies on the stated prohibition on introspection or runner changes. Independent Role B verification and blind solver testing remain separate steps.
'''
(a/'A-REPORT.md').write_text(report)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
print(json.dumps(status,indent=2))
