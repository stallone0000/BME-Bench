"""Check the final Docker receipts against the public specifications."""
from pathlib import Path
import ast
import hashlib
import json
import re
import statistics
import subprocess

r=Path(__file__).resolve().parent
a=r.parent
t=a.parents[1]/'tasks'/a.name
f=r/'final'
subprocess.run(['sha256sum','--check','--quiet',str(f/'freeze.sha256')],check=True)
contract=(t/'environment/CONTRACT.md').read_text()
names=['current','direction','transport','peak','field']
ceilings={}
for line in contract.splitlines():
    if line.startswith('| ') and not line.startswith('| Scope'):
        scope,*nums=map(str.strip,line.strip('|').split('|'))
        ceilings[scope.lower()]=dict(zip(names,map(float,nums),strict=True))
assert len(ceilings)==5
for k in names:
    assert ceilings['pooled'][k] < statistics.mean(row[k] for label,row in ceilings.items() if label!='pooled')
def readvar(source,key):
    return next(ast.literal_eval(st.value) for st in ast.parse(source).body if isinstance(st,ast.Assign) and getattr(st.targets[0],'id',None)==key)
src=(t/'tests/run_verifier.py').read_text()
assert readvar(src,'LIMITS')==ceilings
seed=int((f/'seed').read_text())
assert seed!=readvar(src,'MASTER')
assert (f/'validation-tests/run_verifier.py').read_text()==re.sub(r'(?m)^MASTER = \d+',f'MASTER = {seed}',src)
for file in ('head0.npz','head1.npz','worker_exec.py','test.sh'):
    assert (t/'tests'/file).read_bytes()==(f/'validation-tests'/file).read_bytes()
def receipt(d):
    x=json.loads((d/'results.json').read_text())
    cases={c['name']:c for c in x['cases']}
    assert len(cases)==x['counts']['total']
    assert float((d/'reward.txt').read_text())==float(all(c['passed'] for c in cases.values()))
    return x,cases
def validate(d):
    x,cases=receipt(d)
    assert x['counts']['total']==20
    assert cases['determinism_and_session_independence']['detail']['max_abs_diff']==0
    rows={}
    for k,lim in ceilings.items():
        case=cases[k+'_limits' if k!='pooled' else 'pooled_eight_session_sla']
        assert case['detail']['limits']==lim
        actual=case['detail']['metrics']
        for key in names:
            vals=[c['detail']['metrics'][key] for c in cases.values()
                  if re.fullmatch('s[0-7]',c['name']) and (k=='pooled' or c['family']==k)]
            assert len(vals)==(8 if k=='pooled' else 2)
            assert abs(actual[key]-statistics.mean(vals))<1.e-12
        margin=[100*(1-actual[key]/lim[key]) for key in names]
        assert case['passed']==(min(margin)>=0)
        rows[k]=margin
    return x,cases,rows
runs=['dev1','dev2','validation1','validation2']
controls=['r0_winner','strong_competent_baseline','joint_pca','decoupled_or_static','standalone_bypass','nop']
def digest(d):return (d/'submission.sha256').read_text()
def allmetrics(cases):return {k:c['detail']['metrics'] for k,c in cases.items() if 'metrics' in c['detail']}
ref={}
margins=[]
times=[]
rss=[]
out={}
for run in runs:
    x,cases,rows=validate(f/run)
    assert x['counts']['pass']==20
    assert digest(f/run)==digest(f/'dev1')
    assert ref.setdefault(run[:-1],allmetrics(cases))==allmetrics(cases)
    ms=sum(rows.values(),[])
    margins.extend(ms)
    s=x['summary']
    ratio=min(560/s['total_wall_sec'],510/s['worker_wall_sec'])
    assert ratio>=4 and min(ms)>=15 and max(ms)<=24,(run,ratio,min(ms),max(ms))
    times.append(ratio)
    rss.append(s['combined_rss_mib'])
    print(run,min(ms),max(ms),ratio)
    out[run]=dict(metrics=allmetrics(cases),margins=rows,summary=s)
for ctrl in controls:
    d=f/ctrl
    x,cases=receipt(d)
    assert (d/'reward.txt').read_text().strip()=='0.0'
    fails=[n for n,c in cases.items() if not c['passed']]
    if ctrl=='nop':
        assert len(fails)==2 and all(n.startswith('static_') for n in fails)
    else:
        x,cases,rows=validate(d)
        if ctrl=='standalone_bypass':
            assert fails==['two_stage_pipeline_and_anti_bypass']
            assert allmetrics(cases)==ref['dev']
        else:
            assert len(fails)==5 and all(n.endswith(('_limits','_sla')) for n in fails)
            assert all(sum(m<0 for m in row)>=2 for row in rows.values())
    print(ctrl,fails)
    out[ctrl]=dict(failures=fails,metrics=allmetrics(cases),summary=x['summary'])
winner=a/'a-controls/r0_winner'
for line in digest(f/'r0_winner').splitlines():
    sha,p=line.split()
    assert hashlib.sha256((winner/p).read_bytes()).hexdigest()==sha
assert digest(f/'r0_winner')==digest(r/'positive')
prior=json.loads((r/'harbor-r0.json').read_text())
pos,pc=receipt(r/'positive')
assert all(c['passed'] for c in pc.values())
first='A1_h0_balanced'
assert pc[first]['detail']['metrics']==next(c['detail']['metrics'] for c in prior['cases'] if c['name']==first)
print('Archived session matches at full precision')
out['range']=[min(margins),max(margins)]
out['min_ratio']=min(times)
out['max_rss']=max(rss)
(f/'evidence.json').write_text(json.dumps(out,indent=2)+'\n')
