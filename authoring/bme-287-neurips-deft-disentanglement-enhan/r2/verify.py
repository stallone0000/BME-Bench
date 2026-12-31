"""Recompute both sets of ceilings from additive statistics and certify all runs."""
import json,hashlib,subprocess,math,sys
from pathlib import Path
here=Path(__file__).resolve().parent
a=here.parent
root=a.parents[1]
t=root/'tasks'/a.name
out=a/'results/r2'
limits=json.loads((here/'limits.json').read_text())
names=['suppression','subject','change','lateralization','reconstruction','quiet']
controls=['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
oracle=['oracle','validation','repeat-dev','repeat-validation']
def load(name):
    p=out/name
    d=json.loads((p/'results.json').read_text())
    assert d['reward']==float((p/'reward.txt').read_text())
    assert d['counts']['total']==43
    assert 'Interface OK' in (p/'stdout').read_text()
    return d
def inspect(name):
    d=load(name)
    cases={c['name']:c for c in d['cases']}
    cohorts=d['cohorts']
    assert len(cohorts)==12
    margin={}
    scores={}
    for regime,values in limits.items():
        selected=[c for c in cohorts if regime=='pooled' or regime==c['regime']]
        assert len(selected)==(12 if regime=='pooled' else 3)
        for axis,cap in zip(names,values,strict=True):
            label=regime+'_'+axis
            case=cases[label]
            m=case['metrics']
            assert m['ceiling']==cap
            e,n=zip(*(r['errors'][axis] for r in selected))
            if regime=='pooled':
                # Mirror the ordered float64 accumulation in the isolated grader.
                pooled = 0.0
                for value in e:
                    pooled += value
                val=math.sqrt(pooled/sum(n))
            else:
                val=max(math.sqrt(x/y) for x,y in zip(e,n))
            assert val==m.get('worst',m.get('pooled')) and case['passed']==(val<=cap)
            margin[label]=(1-val/cap)*100
            scores[label]=val
    failed=[c['name'] for c in d['cases'][:13] if not c['passed']]
    assert failed==(['frozen_prefix_byte_match'] if name=='standalone_bypass' else [])
    nr=[k[7:] for k,v in d['families'].items() if k.startswith('regime_') and not v['passed']]
    violations=[r['cohort'] for r in cohorts if any(r['rms'][m]>cap for m,cap in zip(names,limits[r['regime']]))]
    runtime={k:v for case in d['cases'][:13] for k,v in case.get('metrics',{}).items() if k.endswith('_sec') or k in ('combined_peak_rss_mib','max_abs_diff')}
    wall=int((out/name/'wall.txt').read_text())
    if name in oracle:
        assert d['reward']==1 and d['counts']['pass']==43
        assert 15<=min(margin.values()) and max(margin.values())<=24, (name,min(margin.items(),key=lambda z:z[1]),max(margin.items(),key=lambda z:z[1]))
        assert wall<=150 and runtime['total_prepare_sec']<=60
        assert runtime['max_call_sec']<=17.5 and runtime['replay_sec']<=17.5
        assert max(runtime['main_startup_sec'],runtime['replay_startup_sec'])<=7.5
        assert runtime['max_abs_diff']==0
    else:
        assert d['reward']==0
        if name!='standalone_bypass':
            assert len(nr)==4 and d['families']['pooled_multi_regime_sla']['fail']>0
    print(name, d['reward'],d['counts']['pass'],min(margin.values()),max(margin.values()),wall,nr, len(violations))
    return dict(reward=d['reward'],checks=d['counts'],failed_regimes=nr,failed_sessions=len(violations),wall_sec=wall,**runtime,scores=scores,margin=margin)
def verify():
    for path,cwd in [('frozen.sha256',t),('controls.sha256',a)]:
        subprocess.run(['sha256sum','--check',str(out/path)],cwd=cwd,check=True)
    subprocess.run([sys.executable,str(here/'recover.py')],check=True)
    text=(t/'environment/CONTRACT.md').read_text()
    for reg,nums in limits.items():
        row=next(r for r in text.splitlines() if r.startswith('| '+reg.capitalize()+' |'))
        assert list(map(float,row.split('|')[2:-1]))==nums
    trial,=(root/'synth/harbor-jobs').glob('*287*1798715261/*__VXheFAb')
    assert load('archive')['reward']==1
    assert load('archive')['cases'][-30:]==json.loads((trial/'verifier/results.json').read_text())['cases'][-30:]
    data={n:inspect(n) for n in oracle+controls}
    def digests(n):
        return [(r['output_sha256'],r['errors']) for r in load(n)['cohorts']]
    assert digests('oracle')==digests('repeat-dev')==digests('standalone_bypass')
    assert digests('validation')==digests('repeat-validation')
    assert all(x!=y for x,y in zip(digests('oracle'),digests('validation')))
    (out/'verified.json').write_text(json.dumps(data,indent=2)+'\n')
    return data
if __name__=='__main__':
    if len(sys.argv)>1:
        for arg in sys.argv[1:]:inspect(arg)
    else:verify()
