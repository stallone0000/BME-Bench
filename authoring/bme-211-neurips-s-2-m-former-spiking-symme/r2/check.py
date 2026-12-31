"""Recompute all margins from raw loss values, never from rounded displays."""
import hashlib,json,re,sys
from pathlib import Path
here=Path(__file__).resolve().parent
t=here.parents[2]/'tasks'/here.parent.name
suite=here/'final'
axes='FMCESU'
for line in (here/'frozen.sha256').read_text().splitlines():
    digest,name=line.split()
    assert hashlib.sha256((t/name).read_bytes()).hexdigest()==digest
p=(t/'environment/CONTRACT.md').read_text()
table=[line.split('|')[1:-1] for line in p.splitlines() if line.startswith('| ')][2:]
assert len(table)==7
scope={}
w=(t/'tests/workloads.py').read_text()
exec(w[w.index('REGIMES ='):w.index('def _ar2')],scope)
caps=scope['CEILINGS']
for cells,r in zip(table,caps):
    assert cells[0].strip()==scope['REGIME_LABELS'].get(r,'Pooled')
    assert dict(zip(axes,map(float,cells[1:])))==caps[r]
for m in axes:
    assert caps['pooled'][m]<sum(caps[r][m] for r in scope['REGIMES'])/6
for f in t.rglob('*'):
    assert '__pycache__' not in str(f)
    if f.is_file():
        assert not re.search(r'(?i)neurips|arxiv|github|s2m.former|branchformer|jackiewang|shiqilong|hongyisen|zhousongtang|/data/shared|labdata|spark-7873|hf-mirror|modelscope|tsinghua|https?://',f.read_text()), f
assert (t/'environment/circuit.py').read_bytes()==(t/'tests/frozen_circuit.py').read_bytes()
oracle=['oracle','repeat','fresh','fresh_repeat']
controls=['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop','point','fixed_route','common_sensitivity']
evidence={}
for name in oracle+controls:
    f=suite/(name+'.json')
    if 'partial' in sys.argv and (not f.exists() or not f.stat().st_size): continue
    d=json.loads(f.read_text())
    tm=re.search(r'real\s+(\d+)m([\d.]+)s',f.with_suffix('.log').read_text())
    wall=60*int(tm[1])+float(tm[2])
    assert len(d['cases'])==d['counts']['total']==52
    assert d['reward']==float(all(c['passed'] for c in d['cases']))
    assert d['reward']==float(name in oracle),name
    failures=[r for r in scope['REGIMES'] if d['families']['regime_'+r]['failed']]
    print(name,d['reward'],d['counts']['pass'],len(failures),wall)
    data=evidence[name]=dict(reward=d['reward'],checks=d['counts'],failed_regimes=failures,wall_sec=wall,timing=d['timing'],metrics=d['metrics'])
    if name=='nop':
        assert not d['timing']['probes']['returncode']==0
        continue
    assert all(c['passed'] for c in d['cases'][:10] if name!='standalone_bypass' or c['name']!='receive_py_intact')
    for run in ['probes','scored_batch']:
        q=d['timing'][run]
        assert not q['timed_out'] and q['returncode']==0 and q['rss_mib']<=1536
    assert len(d['metrics'])==7
    for r,row in d['metrics'].items():
        for m,value in row.items():
            check=next(c for c in d['cases'] if c['name']==f'{r}_{m}')
            assert check['value']==value and check['ceiling']==caps[r][m]
            assert check['passed']==(value<=caps[r][m])
    if name=='r1_winner':
        assert len(failures)==6
    if name=='standalone_bypass':
        assert d['counts']['fail']==1 and not d['cases'][0]['passed']
        assert d['metrics']==evidence['oracle']['metrics']
    elif name=='common_sensitivity':
        assert failures==['slow_reference_motion'] and d['families']['pooled_sla']['failed']==0
    elif name in controls:
        assert len(failures)>=4
    else:
        assert wall<=150 and d['timing']['scored_batch']['elapsed_sec']<=120 and d['timing']['probes']['elapsed_sec']<=22.5
        if name=='repeat': assert d['metrics']==evidence['oracle']['metrics']
        if name=='fresh_repeat': assert d['metrics']==evidence['fresh']['metrics']
        if name=='fresh': assert d['metrics']!=evidence['oracle']['metrics']
        margins={r:{m:100*(1-d['metrics'][r][m]/caps[r][m]) for m in axes} for r in caps}
        binding={m:min(margins[r][m] for r in scope['REGIMES']) for m in axes}
        data['headroom_pct']=margins
        data['worst_regime_pct']=binding
        print('binding',list(map(lambda x:round(x,3),[*binding.values(),*margins['pooled'].values()])))
        print('outside 15-24',[(r,k,round(v,4)) for r,row in margins.items() for k,v in row.items() if not 15<=v<=24])
        assert all(15<=v<=24 for v in [*binding.values(),*margins['pooled'].values()])
        assert all(15<=v<=28 for row in margins.values() for v in row.values())
if 'partial' not in sys.argv:
    assert len(evidence)==12
    (here/'evidence.json').write_text(json.dumps(evidence,indent=2)+'\n')
