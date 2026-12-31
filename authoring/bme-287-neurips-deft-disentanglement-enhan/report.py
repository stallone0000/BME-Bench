"""Check the new Docker and Harbor evidence before publishing the handoff."""
from pathlib import Path
import json
import re
import subprocess

a = Path(__file__).resolve().parent
task = a.parents[1]/'tasks'/a.name
root = a/'results/repair'
harbor = a.parents[1]/'synth/a-repair-jobs'/(a.name+'-oracle-robust')
for name, base in [('locked',a),('frozen',task)]:
    subprocess.run(['sha256sum','-c',root/(name+'.sha256')],check=True,cwd=base)

def read(label):
    r = json.loads((root/(label+'.json')).read_text())
    log = dict(line.split(maxsplit=1) for line in (root/(label+'.log')).read_text().splitlines())
    r['wall'] = int(log['elapsed'])
    r['mem'] = int(log['peak'])/2**20
    r['hash'] = log.get('sha256')
    r['cohorts'] = [c for c in r['cases'] if c['name'].startswith('cohort_')]
    assert len(r['cohorts'])==12 and r['mem']<3072
    assert r['families']['contract_and_integrity']['pass']==5
    assert r['families']['resource_budgets']['pass']==2
    return r

runs = {}
regression = ['dev', 'fresh', '98432028_', '98432029_']
held = [str(i)+'_' for i in range(98432030,98432034)]
labels = dict(zip(regression+held, ['8192']+list(map(str,range(98432027,98432034)))))
for group in [*regression,*held,'b']:
    pair = [read('oracle_'+group+str(j)) for j in (1,2)]
    for r in pair:
        assert r['counts']['pass']==24 and r['reward']==1 and r['wall']<=120
        assert any('max_abs_diff=0.00e+00' in c['detail'] for c in r['cases'])
    x,y=pair
    assert x['metrics']==y['metrics']
    assert [c['metrics'] for c in x['cohorts']]==[c['metrics'] for c in y['cohorts']]
    if group!='b':
        assert x['hash'] and x['hash']==y['hash']
    runs[group]=pair
assert len({runs[k][0]['hash'] for k in regression+held})==8
native=json.loads(next(harbor.glob('*/verifier/results.json')).read_text())
assert native['metrics']==runs['b'][0]['metrics'] and native['reward']==1
assert json.loads((harbor/'result.json').read_text())['stats']['n_errored_trials']==0
job_seconds=int(re.search(r'Total runtime: (\d+)s', (root/'harbor.log').read_text())[1])
resource_case=next(c for c in native['cases'] if c['name']=='resource_memory_budget')
rss=float(re.search(r'combined_peak_rss=([0-9.]+)',resource_case['detail'])[1])
assert 4*job_seconds<=600 and job_seconds<=120 and rss<=3072
trace = (root/'trace.log').read_text().splitlines()
assert trace[:2]==['Interface OK']*2
values = [float(line.split()[i]) for line in trace[2:4] for i in (3,5)]
assert values[2]>values[0] and values[3]>values[1]
assert round(values[0],6)==native['cases'][2]['metrics']['suppression']
scale_lines=(root/'scale.log').read_text().splitlines()
assert len(scale_lines)==12 and all(float(line.split()[-1])<1e-7 for line in scale_lines)
out=[(a/'architecture.md').read_text().format(*values)]
put=out.append
put('## Continuous error limits\n')
put('Margin is 100 × (1 − error / ceiling). Each cell reports the RMS error followed by its margin. The maximum is the largest of the twelve cohort scores for that metric. Full precision is used for decisions. The verifier exports six decimals for errors and two for margins.\n')
margins = {k:[] for k in runs}
for title,subset in [('Development and regression',regression),('Independent stress and frozen blind',held+['b'])]:
    put('### '+title+'\n')
    put('| Metric | Lock | Ceiling | '+' | '.join(labels.get(k,'Frozen blind') for k in subset)+' |')
    put('|---|---|---:|'+'---:|'*len(subset))
    for axis in native['metrics']:
        for stat,lock in [('mean','mean'),('max','single')]:
            cells=[]
            for group in subset:
                m=runs[group][0]['metrics'][axis]
                h=m[lock+'_headroom_pct']
                margins[group].append(h)
                cells.append(f"{m[stat]:.6f} ({h:.2f}%)")
            put(f"| {axis} | {stat} | {m[lock+'_ceiling']} | "+' | '.join(cells)+' |')
    put('')
for group,v in margins.items():
    print(group, min(v), max(v), v)
def binding_limits(groups):
    return [min(values) for values in zip(*(margins[k] for k in groups))]
binding = binding_limits(held)
dev = binding_limits(regression)
print('Binding', binding)
put('Every run must independently pass all 10 ceilings. For each lock the binding margin is the smallest over the four seeds in that group. This is equivalent to using the largest error for that lock. No averaging across seeds determines acceptance. Individual margins above 24% are shown in the tables.\n')
put('| Metric | Regression mean | Regression maximum | Unseen mean | Unseen maximum |')
put('|---|---:|---:|---:|---:|')
for j,axis in enumerate(native['metrics']):
    put(f'| {axis} | {dev[2*j]:.2f}% | {dev[2*j+1]:.2f}% | {binding[2*j]:.2f}% | {binding[2*j+1]:.2f}% |')
put('\nThe binding stress results come from the private physical sweep. The frozen blind suite alone leaves wider margins than the requested interval. Its verifier and public acceptance rules have been preserved per the repair request. The blind regression improved from 12/24 to 24/24, including both subject and reconstruction locks.\n')
put('## Determinism, hard checks and resources\n')
put('| Suite | Run | Checks | Replay difference | Wall s | Timeout factor | Cgroup MiB | Reward |')
put('|---|---:|---:|---:|---:|---:|---:|---:|')
for group,pair in runs.items():
    for j,r in enumerate(pair,1):
        put(f"| {labels.get(group,group)} | {j} | 24/24 | 0 | {r['wall']} | {600/r['wall']:.1f}× | {r['mem']:.1f} | 1.0 |")
put('\nAll 12 cohort decisions include the finite posterior and absolute bounds checks (4, 2, 4). Five integrity checks, five global means and two resource checks complete the 24. Every repeated cohort metric matched. All adapter output bytes matched across repeats on development and held-out suites. The blind worker replay also gave zero difference. The Harbor 0.28.0 oracle job in synth/a-repair-jobs/'+harbor.name+' returned 1.0 in '+str(job_seconds)+' seconds with zero exceptions, 24/24 passes and '+str(rss)+' MiB combined peak RSS. This sum of process maxima is distinct from cgroup peak usage.\n')
put('## Controls\n')
put('The untouched image and the detached solver both leave the deployed method unchanged. The static inverse screens bad electrodes, unmixes five sources and debiases power without tracking gains. The strong control uses the exact method body of Role B control 6, including 32 robust alternating updates, smooth log-gain projection, GLS unmixing, noise correction, temporal covariance, subject update and phase correction. Its residual weights use a rational downweighting function.\n')
put('| Suite | Control | Checks passed | Failed cohorts | Failed pooled axes | Reward |')
put('|---|---|---:|---:|---:|---:|')
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
strong={}
for suffix,label in [('', 'dev'),('_blind','blind')]:
    for control in controls:
        r=read(control+suffix)
        assert r['reward']==0
        count=r['counts']
        missed=sum(not c['passed'] for c in r['cohorts'])
        pooled=sum(m['mean']>m['mean_ceiling'] for m in r['metrics'].values()) if r['metrics'] else 'incomplete'
        put(f"| {label} | {control} | {count['pass']}/{count['total']} | {missed}/12 | {pooled} | 0.0 |")
    strong[label]=r
put('\nAn incomplete mean indicates a hard bound violation prevented full scoring. The strong control completed every cohort.\n')
put('| Suite | Cohort | Single-cohort ceilings exceeded by strong control |')
put('|---|---|---|')
for label,r in strong.items():
    failed=[]
    for c in r['cohorts']:
        misses=[k for k,m in r['metrics'].items() if c['metrics'][k]>m['single_ceiling']]
        if len(misses)>=2:
            failed.append(c['name'])
        if misses:
            put(f"| {label} | {c['name']} | "+', '.join(misses)+' |')
    assert len(failed)>=4
    if label=='dev':
        n_failed=len(failed)
put('\n## Reproduction\n')
put('Build environment/ with tag bmebench-a-'+a.name+':dev. From the private directory run `./measure oracle_b1 oracle_b2` and `./repeat-stress` and `./measure '+' '.join(controls+[c+'_blind' for c in controls])+'`. The private runner mounts the solution, tests, controls and dev scripts read-only. See results/repair/ for JSON, logs and input manifests. Run audit.py with the Harbor environment and report.py to validate the evidence and regenerate the handoff. For the auxiliary checks run `./run bash -ec "python3 smoke.py && /solution/solve.sh && python3 smoke.py && python3 /devtools/trace.py && python3 /devtools/scale_check.py"`. Remove the temporary dev tag after use.')
assert all(15<=h<=24 for h in dev + binding)
assert all(m>=15 for group in regression+held for m in margins[group])
assert all(runs[k][0]['reward']==1.0 for k in held)
(a/'A-REPORT.md').write_text('\n'.join(out)+'\n')
seed=json.loads((a/'seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['200 Hz multichannel EEG unmixing with smooth gain drift and contact faults','Gated precision fusion with static and dynamic transitions','Subject-conditioned motor rhythm reconstruction and lateralization'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=n_failed)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
