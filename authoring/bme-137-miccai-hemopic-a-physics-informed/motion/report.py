from pathlib import Path
import json
root=Path(__file__).resolve().parent
a=root.parent
task=a.parents[1]/'tasks'/a.name
spec=json.loads((a/'seed_spec.json').read_text())
controls='nop standalone_bypass decoupled_or_static strong_competent_baseline'.split()
runs=['dev-1','dev-2','blind-1','blind-2']
axes='Passage Transit Storage Arrival Response Flow'.split()
logs={n:json.loads((root/n/'results.json').read_text()) for n in runs+controls+['pointwise']}
def metrics(name):
    return {(c['regime'],c['family']):c['value'] for c in logs[name]['cases'] if 'value' in c}
def peak(name):
    return int((root/name/'memory').read_text())
limits=dict(zip(((i,k) for i in range(13) for k in axes),map(float,(task/'tests/limits').read_text().split())))
old=dict(zip(limits,map(float,(root/'original-limits').read_text().split())))
rewards={n:float((root/n/'reward.txt').read_text()) for n in logs}
miss={i:[k for k in axes if metrics(controls[-1])[i,k]>limits[i,k]] for i in range(13)}
failed=sum(len(miss[i])>=2 for i in range(1,13))
lines=['# Paired perfusion repair','',
'The two observed pressure resets and the withheld third reset share a regional volume, inflow, relaxation time and two delivery branches. The fixed pipeline calls the adapted upstream discharge and tracer implementations for every submission. The private grader independently integrates every state and recomputes maps. It also checks both edited source files, calls to both extensions and both forward models, input integrity, positivity, output bounds, peak normalization and central volume closure. See PROVENANCE.md for source correspondence.',
'',
'The previous pointwise robust fit could discard the timing information in an entire motion excursion. The revised inverse solver fits a common displacement in each three-frame detector block. It eliminates this nuisance variable in both the residual and the spatial normal matrix. Within-block differences still constrain the arrival time. Missing samples carry zero weight. A banded solve couples adjacent regions across both acquisitions. A robust first harmonic estimates the slowly varying vascular fraction. The delayed fraction retains its own measured prior. The arterial estimate uses robust panel selection and a normalized two-pulse model. The fitted volume-to-flow ratio constrains prior fusion and the feasible projection.',
'',
'The scalar upstream comparison on 480 trajectories, derivative checks, projected normal equations, pressure floor and feasible endpoints are recorded in validation.log. The task is CPU-only. Tests use the unchanged independent acquisition generator, scoring and workers. Calibration used 781653 and 910328. The independent replay changes only the generator seed to 64713829. Each suite has 12 protocols, five batches each, 36 strips per batch and 32 regions per strip. No seed or protocol identifier enters the solver.',
'','## Original repair targets','','| Regime | Axis | Original ceiling | 85% target | Dev | Fresh |','|---|---|---:|---:|---:|---:|']
for i in (9,12):
    for k in ('Passage','Arrival'):
        u=old[i,k]
        lines.append(f'| {i} | {k} | {u:.6f} | {.85*u:.8f} | {metrics(runs[0])[i,k]:.9f} | {metrics(runs[2])[i,k]:.9f} |')
lines+=['','## Docker verification','','Each run uses two CPUs, no network and a 3 GiB cgroup. Times cover the grader. RSS sums sampled worker and grader pages. The cgroup peak includes the shell and file cache. All resource figures are bytes.','','| Run | Reward | Pass | Fail | Seconds | Sampled RSS | Cgroup peak |','|---|---:|---:|---:|---:|---:|---:|']
for n,d in logs.items():
    counts=d['counts']
    lines.append(f"| {n} | {rewards[n]} | {counts['pass']} | {counts['fail']} | {d['seconds']:.3f} | {d['peak_rss_bytes']} | {peak(n)} |")
lines+=['','The pointwise row is an additional ablation using the complete previous oracle with the final thresholds. It retains the coupled spatial solver but weights samples separately during motion. The original Role B regression examples and the new fitted arrival errors are recorded in motion/witness.log.','', 'The untouched starter and separate script fail the source check. The static estimator combines median vessel signals and clipped regional priors. The strong control uses the independent panel fit, missing-data interpolation, iterative detector inversion, drift and mixed vascular response, paired robust regional Gauss–Newton updates and prior fusion. Both numerical controls must pass all 60 batch checks.',
'',f'The strong solver misses at least two limits in {failed} regimes.','',
'## Accuracy','','Cells show development and independent margins in percent, computed as 100 × (1 − error / limit). Full precision scores and checks are in motion/<run>/results.json.','','| Regime | '+' | '.join(axes)+' | Strong misses |','|---|'+'---:|'*6+'---|']
margins=[]
for i in range(13):
    row=[]
    for k in axes:
        m=[100*(1-metrics(n)[i,k]/limits[i,k]) for n in runs[::2]]
        margins+=m
        row.append(' / '.join(f'{x:.2f}' for x in m))
    lines.append('| '+str(i or 'Pool')+' | '+' | '.join(row)+' | '+', '.join(miss[i])+' |')
print(*lines[-13:],sep='\n')
print(min(margins),max(margins),failed)
slow=max(logs[n]['seconds'] for n in runs)
lines+=['',f'The 600 s verifier budget is {600/slow:.2f} times the slowest final oracle replay. Repeats match exactly on every batch error and all aggregate values. Original and final limits are compared in motion/original-limits and tests/limits. Reproduce with bash final-checks.sh from this directory.']
for n in runs:
    assert rewards[n]==1 and logs[n]['counts']=={'total':140,'pass':140,'fail':0}
    assert peak(n)<=3*2**30
for name in controls+['pointwise']:
    assert rewards[name]==0
for name in controls[2:]:
    assert logs[name]['families']['batch']['pass']==60
for n,m in zip(runs[::2],runs[1::2]):
    assert metrics(n)==metrics(m)
    def batches(name):
        return {(c['regime'],c['batch']):c['errors'] for c in logs[name]['cases'] if 'errors' in c}
    assert batches(n)==batches(m)
assert min(margins)>=15 and max(margins)<=28 and failed>=4 and slow<=120
assert all(limits[k]<=old[k] for k in limits)
(a/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
status={k:spec[k] for k in ('task_id','subdomain','stack','repo_url')}
status.update(status='ready_for_b',gpu_required=False,commit_sha=spec['head_sha'],
 real_system_mechanisms=['outlet pressure relaxation','compartment tracer balance','paired spatial inverse fit with coherent motion','central-volume maps and held-out pressure response'],
 wrong_controls_failed=4,strong_baseline_failed_regimes=failed)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
