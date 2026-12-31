from pathlib import Path
import json,ast,os,math
a=Path(__file__).parent
t=a.parent.parent/'tasks'/a.name
logs=a/'logs'
def read(n):
    return (logs/n).read_text().splitlines()
def result(n,tag):
    return next(line.split()[1:] for line in read(n) if line.startswith(tag+' '))
def metrics(n,tag):
    return list(map(float,result(n,tag)))
def regime(n):
    return [line.split()[2:] for line in read(n) if line.startswith('regime ')]
def fmt(x):
    return f'{x:.6f}'
def row(items):
    return '| '+' | '.join(map(str,items))+' |\n'
def tab(heading):
    return row(heading)+row(['---']*len(heading))
def summary(n):
    return [n,*[fmt(v) for v in metrics(n,'pooled')],sum(int(r[-1])>0 for r in regime(n)),sum(int(r[-1])>1 for r in regime(n)),read(n)[-2]]
def evidence(n):
    return row([n,read(n)[-2],round(metrics(n,'seconds')[0],3),int(read(n)[-1]),result(n,'digest')[0]])
def named(source,name):
    return ast.literal_eval(next(q.value for q in ast.parse((t/'tests'/source).read_text()).body if isinstance(q,ast.Assign) and q.targets[0].id==name))
s=(a/'report-body.md').read_text()
runs=['dev1','dev2','unseen1','unseen2','blind1','blind2','finaldev']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
for n in runs:
    assert len(regime(n))==12 and read(n)[-2]=='1.0'
    assert metrics(n,'seconds')[0]<=120 and int(read(n)[-1])<3*1024**3
assert result('finaldev','digest')==result('dev1','digest')
for p in ['dev','unseen','blind']:
    assert result(p+'1','digest')==result(p+'2','digest')
for n in controls:
    assert read(n)[-2]=='0.0'
s+='\n## Verification runs\n\n'+tab(['Suite','Reward','Verifier seconds','Cgroup peak bytes','SHA-256 of all output arrays'])
for n in runs:
    s+=evidence(n)
s+='\nThe maximum measured time left %.2f× timeout headroom. No GPU was attached.\n'%(600/max(metrics(n,'seconds')[0] for n in runs))
s+='\n## Limits and headroom\n\nHeadroom is 100 × (limit − observed) / limit. Worst means the maximum of each individual regime statistic. A maximum may come from a different regime in each column.\n\n'
s+=tab(['Scope','Metric','Ceiling','Dev','Margin','Independent','Margin','Blind','Margin'])
for tag,names,limits in [('pooled',['Log loss','Drug Brier','Assay displacement','Large ordinal mass','Lookup RMSE'],[.300,.158,.0635,.042,.138]),('worst',['Log loss','Joint ordinal norm','Large ordinal mass','Lookup RMSE','Displacement plus surcharge'],[.605,.3745,.069,.200,.156])]:
    for key,m,x,y,z in zip(names,limits,metrics('dev1',tag),metrics('unseen1',tag),metrics('blind1',tag)):
        assert all(.15<=1-q/m<=.24 for q in [x,y,z]),(key,m,x,y)
        s+=row([tag,key,m,fmt(x),f'{100*(1-x/m):.2f}%',fmt(y),f'{100*(1-y/m):.2f}%',fmt(z),f'{100*(1-z/m):.2f}%'])
s+='\nEach suite covers 144 pairs and 55,296 unresolved rows. The reference passed all 144 shape, probability, exact pin and forbidden-column checks and all 60 regime inequalities per suite. Binary requirements have no percentage margin.\n'
s+='\n## Controls on the dev suite\n\n'+tab(['Control','Log loss','Brier','Decile','Large mass','RMSE','Failed regimes','At least two breaches','Reward'])
for n in controls[:2]:
    s+=row([n]+['—']*7+['0.0'])
for n in controls[2:]:
    s+=row(summary(n))
n=controls[-1]
fails=sum(int(g[-1])>0 for g in regime(n))
multiple=sum(int(g[-1])>1 for g in regime(n))
assert multiple>=4
s+=f'\nThe strong baseline violated {sum(q>m for q,m in zip(metrics(n,"pooled"),[.300,.158,.0635,.042,.138]))} pooled ceilings, failed {fails} regimes and breached two or more local limits in {multiple}. Both ordinal guards depend on displacement. The five pooled scores and individual regime errors below expose that overlap.\n\n'
s+=tab(['Regime','Log loss','Brier','Decile','Large mass','RMSE','Local breaches'])
for c,g in zip(named('phantom.py','CASES'),regime(n)):
    s+=row([c[0],*[fmt(float(x)) for x in g[:5]],g[-1]])
s+='\n## Reproduction\n\nBuild the environment with the assigned dev tag. From this authoring directory run `bash verify.sh`, `bash blind.sh` and `bash controls.sh`. The runner uses disposable offline containers with a 3 GiB cgroup cap, two CPUs and the four required thread environment variables set to two. The small dense worker limits its numerical pools to one thread. See `logs/` for per-regime scores, checksums, timings and memory. Earlier concurrency diagnostics are in `logs/pre/`. The task image is removed after verification.\n'
(a/'A-REPORT.md').write_text(s)
cfg=json.loads((a/'seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=a.name,subdomain=cfg['subdomain'],stack=cfg['stack'],gpu_required=False,repo_url=cfg['repo_url'],commit_sha=cfg['head_sha'],real_system_mechanisms=['two-view graph encoding with text KL retention','longitudinal inpatient token embedding','probabilistic external vocabulary alignment and frozen lookup'],wrong_controls_failed=4,strong_baseline_failed_regimes=fails,strong_baseline_multiple_breaches=multiple)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
