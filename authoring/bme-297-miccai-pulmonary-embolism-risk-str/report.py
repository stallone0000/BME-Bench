from margins import readlog,head,cap
from pathlib import Path
import json
def row(items):
    return '| '+' | '.join(map(str,items))+' |'
def table(headers, rows):
    return '\n'.join([row(headers),row(['---']*len(headers)),*(row(x) for x in rows)])
def metrics(name):
    return readlog(name+'.log')
def logs(name):
    return Path(name+'.log').read_text().splitlines()
def peak(name):
    return int(logs(name)[-1])/2**20
def elapsed(name):
    return float(next(line.split()[1] for line in logs(name) if line.startswith('elapsed ')))
def rew(name):
    return float(logs(name)[-2].split()[-1])
def grade(name):
    return [head(x,c) for x,c in zip(metrics(name),cap)]
labels='D U S V I B'.split()
def fail(row):
    return ''.join(l for l,m in zip(labels,row) if m<0) or 'pass'
def vals(x):
    return ['%.8f'%v for v in x]
def pct(x):
    return ['%.2f%%'%v for v in x]
runs=['release1','release2','holdout1','holdout2']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
strong=controls[-1]
assert all(rew(x)==1 and elapsed(x)<=120 and peak(x)<3072 for x in runs)
assert all(rew(x)==0 for x in controls)
assert metrics('release1')==metrics('release2') and metrics('holdout1')==metrics('holdout2')
axes=[]
for name in runs[::2]:
    m=grade(name)
    axes.append([name+' pooled',*pct(m[-1])])
    axes.append([name+' tightest regime by axis',*pct(map(min,zip(*m[:-1])))])
    assert min(min(i) for i in m)>=15
    assert max(m[-1])<=24
v=grade(strong)
count=sum(min(x)<0 for x in v[:-1])
two=sum(sum(y<0 for y in x)>=2 for x in v[:-1])
assert two>=4 and sum(y<0 for y in v[-1])>=2
s=Path('architecture.md').read_text()
s+='\n## Deterministic verification\n\n'
s+=table(['Run','Seconds','cgroup peak MiB','Reward'], [[n,elapsed(n),round(peak(n),2),rew(n)] for n in runs])
s+=f'\n\nAll 78 loss entries per suite are identical across repetitions. The 600 s limit is {600/max(map(elapsed,runs)):.2f}× the slowest recorded successful verification. No GPU allocation. The cgroup peak includes the verifier, worker and file cache.\n\n'
s+=table(['Pooled errors']+labels,[[n,*vals(metrics(n)[-1])] for n in [*runs[::2],*controls[2:]]]+[['limit',*vals(cap[-1])]])
s+='\n\nHeadroom is 100 × (1 − error / ceiling). The worst lock uses the minimum headroom over 12 regimes for each axis. Easier nonbinding groups can have substantially more room under a common safety ceiling.\n\n'
s+=table(['Margin']+labels,axes)
s+='\n\nEach valid run met exact shape, finite range, physically feasible volume, group rigidity and source checks on 100% of cases. These are binary gates with zero violations allowed. The two independent graph index implementations agreed within 1e−12 for every submitted field.\n\n'
s+='## Negative controls\n\n'
s+=table(['Control','Reward','Failed locks'],[[n,rew(n),'unchanged module gate' if n in controls[:2] else 'pooled '+fail(grade(n)[-1])+', '+str(sum(min(x)<0 for x in grade(n)[:-1]))+' regimes'] for n in controls])
s+=f'\n\nThe tuned baseline breached at least two ceilings together in {two} regimes, and at least one in {count}. Per-regime failed axes follow. Exact per-regime loss vectors and binary violation matrices remain in the corresponding private logs.\n\n'
s+=table(['Regime','Oracle dev','Oracle stress','Static','Strong'],[[i+1,*[fail(grade(n)[i]) for n in ['release1','holdout1',*controls[2:]]]] for i in range(12)])
s+='\n\n## Full oracle regime margins\n\n'
s+=table(['Suite and regime']+labels,[[n+' '+str(i+1),*pct(x)] for n in runs[::2] for i,x in enumerate(grade(n)[:-1])])
s+='\n'
Path('A-REPORT.md').write_text(s)
d=json.load(open('seed_spec.json'))
Path('A-STATUS.json').write_text(json.dumps(dict(status='ready_for_b',task_id=d['task_id'],subdomain=d['subdomain'],stack=d['stack'],gpu_required=False,repo_url=d['repo_url'],commit_sha=d['head_sha'],real_system_mechanisms=['arterial line graph and patient-global enhancement fusion','paired centerline registration and partial-volume obstruction inference','volume integration and hierarchical obstruction indices'],wrong_controls_failed=4,strong_baseline_failed_regimes=count,strong_baseline_multi_axis_failed_regimes=two), indent=2)+'\n')
