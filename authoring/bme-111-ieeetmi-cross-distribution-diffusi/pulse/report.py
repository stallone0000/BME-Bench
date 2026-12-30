from pathlib import Path
import json,statistics,re
base=Path(__file__).resolve().parent
a=base.parent
task=a.parents[1]/'tasks'/a.name
def read(f):return json.loads(f.read_text())
def get(name):
    path=base/name/'logs/verifier'
    cases=read(path/'results.json')['cases']
    assert len(cases)==18 and cases[-1]['pass'],name
    assert float((path/'reward.txt').read_text())==all(c['pass'] for c in cases)
    return cases
suites=['dev','fresh','blind']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
axes=list(get('dev1')[0]['errors'])
rows=[l.split('|') for l in (task/'environment/CONTRACT.md').read_text().splitlines() if l.startswith('| ') and l.split('|')[1].strip().lower() in axes]
means,caps=([float(row[i]) for row in rows] for i in (-3,-2))
assert len(caps)==5
def margin(x,l):return 100*(1-x/l)
def stats(c):
    result=[]
    for ax,lim,cap,pooled in zip(axes,means,caps,c[12:17]):
        vs=[r['errors'][ax] for r in c[:12]]
        v=pooled['value']
        assert abs(v-statistics.mean(vs))<1e-12 and pooled['ceiling']==lim
        result.append((ax,v,margin(v,lim),max(vs),margin(max(vs),cap)))
    return result
lines=['''# Paired CT repair verification

## Findings and repair

The 18-check paired examination from Role B is the release target. The 19-check Role C receipt predates this protocol. Raw logarithmic readout contains the ratio of accumulated panel flux to current incident fluence. Treating it as a line integral biased initialization when a high-fluence exposure preceded a low-fluence one. Later robust weighting and support selection could preserve the error.

The new baseline initialization removes the estimated reservoir contributions in pulse order and solves the positive spectral transmission quadratic. It initially imputes open-beam flux at invalid channels, then uses the first fitted image to update those channels. Both linear fits use the adapted shifted CG solver. The unknown channel bias starts at zero. Joint fitting then updates material, drift and bias through the complete nonlinear readout and its transpose. Regularization couples adjacent sections and penalizes changes relative to the committed baseline. This is a single algorithm for every acquisition.

The fixed controller still invokes guidance, velocity-to-score conversion and patch aggregation after all 96 updates. The next stage sees this output. The final image enters both scoring and persistence replay. The worker uses local prior evaluations for the terminal correction. See PROVENANCE.md for the exact upstream mapping. This is a CPU phantom test with a small locally trained model. It establishes no clinical performance.

## Counterexample and frozen test

The unchanged Role B verifier and the repaired solution passed 18/18 in pulse/original. All scans and all numerical error formulas remain unchanged in the release. Several original margins exceeded 28%. Only stricter or identical bounds were adopted, published in the contract and applied in grade.py. The original checksums are in b-controls/recheck/frozen.sha256 and the original test copy is in pulse/frozen.

| Seed 811736 | Before | After | Original maximum | Release maximum |
|---|---:|---:|---:|---:|''']
old=read(a/'b-controls/recheck/repeat/logs/verifier/results.json')['cases']
dev=get('dev1')
assert all(r['pass'] for r in get('original'))
for index,ax in enumerate(axes):
    lines.append(f"| {ax} | {old[4]['errors'][ax]:.10g} | {dev[4]['errors'][ax]:.10g} | {[.00109,.000347,.00080,.001795,.00880][index]} | {caps[index]} |")
lines.append("""
| Pooled error | Before | After | Original ceiling | Release ceiling |
|---|---:|---:|---:|---:|""")
for u,v,lim in zip(old[12:17],dev[12:17],means):
    lines.append(f"| {u['name']} | {u['value']:.10g} | {v['value']:.10g} | {u['ceiling']} | {lim} |")
lines.append('''
At baseline stage 1 on this examination the channel RMSE dropped from 0.435 to 0.0646. At the baseline commitment it was 0.000671. The offline check in pulse/physics.log also tested the full response, adjoint and inverse on all 24 rotations. With known missing flux and zero bias the largest noiseless inverse discrepancy was 4.27e−14 or less. Neither truth nor these diagnostic inputs enter solve.sh.

## Headroom and repeatability

Margins are 100 × (1 − error / ceiling). Each maximum is the largest over the four regime maxima. The generator uses 12 consecutive seeds per suite. Development starts at 811732. The first independent draw starts at 843444617, after the solver was fixed and before tightening ceilings. The additional blind draw starts at 272277590, after freezing the full release. Only the generator seed changes. All comparisons use full precision.

| Suite | Axis | Mean | Mean margin | Maximum | Maximum margin |
|---|---|---:|---:|---:|---:|''')
ranges={}
runs={}
for suite in suites:
    x,y=[get(suite+str(i)) for i in (1,2)]
    assert x[:-1]==y[:-1] and all(r['pass'] for r in x)
    if suite!='blind':
        assert x[:12]==get('original' if suite=='dev' else 'validate')[:12]
    vals=[]
    for ax,v,m,w,n in stats(x):
        vals.extend([m,n])
        lines.append(f'| {suite} | {ax} | {v:.10g} | {m:.3f}% | {w:.10g} | {n:.3f}% |')
    ranges[suite]=[min(vals),max(vals)]
    print(suite,ranges[suite])
    runs[suite+'1']=x
    runs[suite+'2']=y
lines.append('''
The first fresh suite meets the 18%–24% target on all ten gates. The additional blind suite remains above the 15% required floor. Its narrowest margin is pooled calibration. The maximum attenuation, maximum calibration and pooled projection margins there also fall below 18%. Both independent suites sample the same phantom family. They do not establish these bounds for every admissible anatomy or acquisition.

## Controls

Private sources under a-controls/pulse reproduce the untouched starter and the three negative implementations from b-controls/recheck. Standalone returns a constant masked field and zero operators. Static uses normalized backprojection with fixed encoder readings. The strong control fits latent tissue, shifts and channel offsets jointly with bounded L-BFGS-B, causal two-reservoir filtering and its adjoint, spectral physics, robust weights, spatial and section TV, a temporal penalty and prior feedback. It uses up to 380, 450, 530 and 650 iterations. The controller independently applies the prior even to a bypass submission.

| Control | Reward | Checks passed | Failed exams | Failed regimes | Failed pooled axes |
|---|---:|---:|---:|---:|---|''')
for name in controls:
    c=get('final/'+name)
    assert c[:12]==get(name)[:12]
    failures=[u for u in c[:12] if not u['pass']]
    groups=len({u['regime'] for u in failures})
    failed=[u['name'] for u in c[12:17] if not u['pass']]
    assert groups==4 and len(failed)>=2
    lines.append(f"| {name} | 0.0 | {sum(u['pass'] for u in c)}/18 | {len(failures)}/12 | {groups}/4 | {', '.join(failed)} |")
lines.append('''
| Strong control | Mean | Maximum | Exam failures |
|---|---:|---:|---:|''')
for (ax,v,m,w,n),limit in zip(stats(c),caps):
    lines.append(f"| {ax} | {v:.10g} | {w:.10g} | {sum(u['errors'][ax]>limit for u in c[:12])}/12 |")
job=next((base/'jobs').glob('native-*'))
trial=next(job.glob('bme-*'))
assert read(job/'lock.json')['harbor']['version']=='0.28.0'
summary=read(job/'result.json')['stats']
assert summary['n_completed_trials']==1 and summary['n_errored_trials']==0
result=read(trial/'result.json')
assert result['exception_info'] is None and result['verifier_result']['rewards']['reward']==1
native=read(trial/'verifier/results.json')['cases']
assert native[:-1]==dev[:-1] and native[-1]['pass']
runs['native']=native
lines.append(f'''
## Execution

Native Harbor 0.28.0 job {job.name}, trial {trial.name}, returned 1.0 without an exception. All 17 non-resource records matched the offline release run. In each pair of offline runs the 12 acquisition records including probes and all five mean records matched exactly. All oracle probes passed at every stage. Each of 24 epochs returned four sets of finite bounded outputs with exact mask support and encoder locks.

| Run | Passed | Seconds | Sampled RSS bytes | Largest probe error |
|---|---:|---:|---:|---:|''')
for name,cases in runs.items():
    peak=max(max(r['probes']) for r in cases[:12])
    lines.append(f"| {name} | 18/18 | {cases[-1]['seconds']:.2f} | {cases[-1]['peak_bytes']} | {peak:.4g} |")
rss=max(c[-1]['peak_bytes'] for c in runs.values())
sec=max(c[-1]['seconds'] for c in runs.values())
assert sec<120 and rss<3*1024**3
lines.append(f'''
The 600 s timeout is {600/sec:.2f} times the slowest final oracle time. Offline Docker verification used the authorized ARM64 imaging base, UID 0, two CPUs, no network, no GPU and a 3 GiB memory cap with swap disabled. The adapter runs as UID 65534. The monitor samples RSS every 100 ms and can miss shorter peaks. The native allocation is 4096 MiB with the same internal sampled RSS guard.

The contract specifies pixel and bin origins, CSR precedence, zero detector extension, reflected response edges, pulse order and locks, cross-epoch state, fixed prior padding, stage and probe order, arithmetic reductions, inclusive ties and the full calibration formula. All 13 public files are hashed in PUBLIC-HANDOFF.md. The tree passed the binary-inclusive anonymity scan. The original 12 examinations, probe inputs, sampler and weights are unchanged.

## Reproduction

Build tasks/{a.name}/environment under the tag bmebench-a-{a.name}:dev. From this authoring directory run bash pulse/check.sh, bash pulse/run.sh dev1, bash pulse/run.sh fresh1 "$PWD/pulse/fresh" and bash pulse/run.sh blind1 "$PWD/pulse/blind". Repeat with suffix 2. For each listed control run subdir=final bash pulse/run.sh CONTROL. The initial unchanged verifier can be rerun with bash pulse/run.sh original "$PWD/pulse/frozen". The native command is in pulse/native.sh. Evidence is stored under pulse/ with the release digests in pulse/final.sha256.
''')
assert ranges['fresh'][0]>=18
assert all(15<=lo<=hi<=24 for lo,hi in ranges.values())
(a/'A-REPORT.md').write_text('\n'.join(lines))
old=read(base/'old-status.json')
status={k:old[k] for k in ('status','task_id','subdomain','stack','gpu_required','repo_url','commit_sha','real_system_mechanisms')}
status.update(status='ready_for_b',dev_seed=811732,validation_seed=843444617,blind_seed=272277590,wrong_controls_failed=len(controls),strong_baseline_failed_regimes=groups,strong_baseline_failed_pooled_axes=len(failed),verifier_cases=18,deterministic_repeats=True,headroom_percent=ranges,peak_sampled_rss_bytes=rss,oracle_max_sec=sec,task_timeout_multiple=600/sec,native_harbor_version='0.28.0',native_oracle_reward=1.0,receipts='pulse/',rewards={**dict.fromkeys(runs,1.),**dict.fromkeys(controls,0.)})
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
