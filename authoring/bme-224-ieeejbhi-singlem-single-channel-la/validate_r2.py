from pathlib import Path
import ast,math,hashlib,json,re
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
results=a/'results/r2'
def get(label):
    return json.loads((results/f'{label}.json').read_text())
def cases(label):
    return {c['name']:c for c in get(label)['cases']}
def reward(label):
    v=float((results/f'{label}.reward').read_text())
    assert v==get(label)['reward']
    return v
def failures(label):
    return [k for k,r in get(label)['families'].items() if k.startswith('regime_') and not r['passed']]
def assignments(name):
    return {n.targets[0].id:n.value for n in ast.parse((t/'tests'/name).read_bytes()).body if isinstance(n,ast.Assign)}
def limits():
    public=[list(map(float,line.split('|')[2:-1])) for line in (t/'environment/CONTRACT.md').read_text().splitlines() if line.startswith('| ') and not line.startswith('| Scope')]
    limits=ast.literal_eval(assignments('workload.py')['LIMITS'])
    assert len(public)==7 and public==[list(r.values()) for r in limits.values()]
    for col in zip(*public):assert col[0]<math.sqrt(sum(x**2 for x in col[1:])/6)
    for name,digest in ast.literal_eval(assignments('grade.py')['IMMUTABLE_FILES']).items():
        assert hashlib.sha256((t/'environment'/name).read_bytes()).hexdigest()==digest
    return limits
def check(label):
    d=get(label)
    print(label,reward(label),d['counts'],round(d.get('subprocess_elapsed_sec',0),3),d.get('total_verify_sec'),len(failures(label)),flush=True)
    assert d['families']['static_integrity_and_contract']['passed']
    if label=='nop':
        assert 'NotImplementedError' in cases(label)['candidate_subprocess_completed']['detail']
        return
    assert d['counts']['total']==66
    assert d['families']['interface_wire_and_boundary']['passed']
    assert d['families']['receiver_probe_and_autograd']['passed']
    if label!='standalone_bypass':assert d['families']['execution_accounting_and_resources']['passed']
    else:assert not cases(label)['hooks_and_budget_q1']['passed']
    pct=[]
    for scope,row in limits().items():
        for key,v in row.items():
            x=d['metrics_summary'][scope][key]
            c=cases(label)[scope+'_'+key]
            assert c['metrics']['limit']==v and c['passed']==(x<=v)
            pct.append((1-x/v)*100)
    assert len(pct)==42
    print(f'  margins {min(pct):.4f} to {max(pct):.4f}')
    return pct
def wall(label):
    return int(re.search(r'wall (\d+)',(results/f'{label}.log').read_text())[1])
controls=['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
runs=['dev','dev-repeat','fresh','fresh-repeat']
def validate():
    all_pct=[]
    for label in runs:
        p=check(label)
        assert reward(label)==1 and 15<=min(p)<=max(p)<=24
        assert get(label)['subprocess_elapsed_sec']<=120 and wall(label)<=150 and get(label)['total_verify_sec']<=150
        all_pct.extend(p)
    for label in ['dev','fresh']:
        for k in ['packet_sha256','metrics_summary']:
            assert get(label)[k]==get(label+'-repeat')[k]
    assert get('dev')['packet_sha256']!=get('fresh')['packet_sha256']
    for label in controls:
        check(label)
        assert reward(label)==0.
        if label=='strong_competent_baseline':assert len(failures(label))>=4
        if label in ['r1_winner','standalone_bypass']:assert len(failures(label))==6
        if label=='decoupled_or_static':assert failures(label) and get(label)['families']['quality_pooled_384']['passed']
    return all_pct
if __name__=='__main__':
    import sys
    if len(sys.argv)==1:validate()
    else:
        for label in sys.argv[1:]:check(label)
