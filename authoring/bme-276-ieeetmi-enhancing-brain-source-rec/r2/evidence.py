"""Independently reconstruct the 25 public decisions from Docker receipts."""
from pathlib import Path
import ast, hashlib, json, re, statistics, subprocess, sys
r=Path(__file__).resolve().parent
a=r.parent
t=a.parents[1]/'tasks'/a.name
f=r/(sys.argv[1] if len(sys.argv)>1 else 'final')
subprocess.run(['sha256sum','--check','--quiet',str(f/'freeze.sha256')],cwd=t.parents[1],check=True)
contract=(t/'environment/CONTRACT.md').read_text()
axes=['Current','Quiet','Transport','Peak','Burst']
limits={}
for line in contract.splitlines():
    if line.startswith('| ') and not line.startswith('| Scope'):
        scope,*values=map(str.strip,line.strip('|').split('|'))
        limits[scope]=dict(zip(axes,map(float,values),strict=True))
assert len(limits)==5
for key in axes:
    assert limits['Pooled'][key] < statistics.mean(row[key] for g,row in limits.items() if g!='Pooled')
src=(t/'tests/b_grader.py').read_text()
def get(key):
    return next(ast.literal_eval(st.value) for st in ast.parse(src).body if isinstance(st,ast.Assign) and getattr(st.targets[0],'id',None)==key)
assert get('CEILINGS')==limits
seed=int((f/'seed').read_text())
assert seed!=get('MASTER_SEED')
for p in (t/'tests').iterdir():
    val=f/'validation-tests'/p.name
    if p.name=='b_grader.py':
        assert val.read_text()==re.sub(r'(?m)^MASTER_SEED = \d+',f'MASTER_SEED = {seed}',src)
    else:assert p.read_bytes()==val.read_bytes()
ids=set(re.findall(r'dict\(id="(.*?)"',src))
assert len(ids)==8
def receipt(run):
    d=f/run
    x=json.loads((d/'results.json').read_text())
    assert len(x['cases'])==x['counts']['total']==34
    assert x['reward']==float((d/'reward.txt').read_text())==float(all(c['pass'] for c in x['cases']))
    hashes=dict((key,sha) for sha,key in (p.split() for p in (d/'submission.sha256').read_text().splitlines()))
    s=x['summary']
    rows=dict(s['regimes'], Pooled=s['pooled'])
    margins={}
    if s['pooled']:
        assert len(s['sessions'])==8
        for g,lim in limits.items():
            assert set(s['sessions'])==ids
            vals=[row if g=='Pooled' else row['by_stress'][g] for row in s['sessions'].values()]
            if g=='Pooled':
                for row in vals:
                    for key in axes:
                        assert abs(row[key]-statistics.mean(v[key] for v in row['by_stress'].values()))<1.e-12
            for key,c in lim.items():
                mean=statistics.mean(v[key] for v in vals)
                assert abs(mean-rows[g][key])<1.e-12
                case=next(test for test in x['cases'] if test['id'].lower().endswith('_'+g.lower()+'_'+key.lower()))
                assert case['metrics']['ceiling']==c and case['pass']==(rows[g][key]<=c)
            margins[g]={key:100*(1-rows[g][key]/c) for key,c in lim.items()}
    return x,hashes,margins
controls=['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
out={'limits':limits,'dev_seed':get('MASTER_SEED'),'validation_seed':seed,'runs':{}}
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
oracle_hash=None
for run in ['dev1','dev2','validation1','validation2']+controls:
    x,h,m=receipt(run)
    s=x['summary']
    fail=[c['id'] for c in x['cases'] if not c['pass']]
    out['runs'][run]=dict(reward=x['reward'],summary=s,failed=fail,margins=m)
    print(run,x['reward'],len(fail),s['worker_wall_sec'],s['total_rss_mib'])
    if run in controls:
        assert x['reward']==0
        if run=='nop':assert 'F1_both_stages_modified' in fail
        elif run=='standalone_bypass':
            assert 'F1_two_stage_runtime_contract' in fail
            assert 'unchanged' in x['cases'][3]['detail'] and 'exception' not in x['cases'][3]['detail']
        else:
            assert len(m)==5 and all(min(row.values())<0 for row in m.values())
            assert all(x['families'][k]['passed'] for k in ('F1_static_and_anti_bypass','F7_determinism_and_resources'))
            assert 'F6_hard_norm_and_finiteness_bounds' not in fail
            if run=='r1_winner':
                for file,sha in h.items():assert digest(a/'a-controls/r1_winner'/file)==sha
        continue
    if oracle_hash is None:oracle_hash=h
    assert oracle_hash==h and x['reward']==1
    assert next(c['metrics']['max_abs_diff'] for c in x['cases'] if c['id']=='F7_repeat_determinism')==0
    if run.endswith('2'):assert out['runs'][run[:-1]+'1']['summary']['sessions']==s['sessions']
    values=[v for row in m.values() for v in row.values()]
    factor=min(510/s['worker_wall_sec'],560/s['grader_wall_sec'])
    print('  margins',min(values),max(values),'runtime',factor)
    assert len(values)==25 and min(values)>=15 and max(values)<=24 and factor>=4
(f/'evidence.json').write_text(json.dumps(out,indent=2)+'\n')
