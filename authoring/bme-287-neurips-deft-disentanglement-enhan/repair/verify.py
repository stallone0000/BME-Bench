"""Check the locked Docker receipts before generating the Role A report."""
import ast,hashlib,json
from pathlib import Path
a=Path(__file__).resolve().parents[1]
t=a.parents[1]/'tasks'/a.name
res=a/'results/repair'
def read(path):
    return json.loads(path.read_text())
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def verify_manifest(path,root):
    for line in path.read_text().splitlines():
        h,p=line.split()
        assert sha(root/p)==h,p
verify_manifest(res/'final.sha256',t)
verify_manifest(res/'controls.sha256',a)
limits=read(a/'repair/ceilings.json')
def parse_limits(path):
    s=path.read_text()
    n=next(x for x in ast.parse(s).body if isinstance(x,ast.AnnAssign) and x.target.id=='CEILINGS')
    return s.replace(ast.get_source_segment(s,n.value),''),ast.literal_eval(n.value)
f=a/'repair/original_verifier.py'
assert sha(f)=='e910ac1a885b881b65f88dd5b55ceaaa2f9f31119223c9b17176a97ce33216b9'
before,old=parse_limits(f)
after,now=parse_limits(t/'tests/run_verifier.py')
assert before==after and now==limits
assert sha(t/'tests/generator.py')=='5f6b7c9ac767c9323d2fe881558a5717f21ab6fe9bb61d87a95b13e1b707a1b9'
contract=(t/'environment/CONTRACT.md').read_text()
for scope,row in limits.items():
    assert '| '+scope+' | '+' | '.join(f'{v:.4f}' for v in row.values())+' |' in contract
    assert all(0<v<=old[scope][k] for k,v in row.items())
assert (t/'environment/model.py').read_bytes()[:11656]==(t/'tests/fixed_model.py').read_bytes()
assert all(not p.name.startswith('.') and not p.is_symlink() for p in t.rglob('*'))
trace=(res/'trace.log').read_text().splitlines()
steps=[line for line in trace if line.startswith('step ') and not line.startswith('step 0 ')]
assert len(steps)==8 and all(line.endswith('new accepted 0') for line in steps)
assert sum(int(line.split()[5]) for line in steps)==12736
assert any('15981' in line and 'minimum gain' in line for line in trace)
assert any('layer4_dynamic.filter_generator' in line for line in trace)
seeds=[x for fn in ['reseed.py','stress.py'] for x in ast.literal_eval(ast.parse((a/'repair'/fn).read_text()).body[0].value)]
assert len(set(seeds))==24
controls={'nop':'final-nop','standalone_bypass':'final-bypass','decoupled_or_static':'final-static','strong_competent_baseline':'strong_competent_baseline'}
oracles=['dev1','dev2','fresh1','fresh2','stress1','stress2']
def load(name):
    folder=res/name
    item=read(folder/'results.json')
    assert item['counts']['total']==45 and float((folder/'reward.txt').read_text())==item['reward']
    item['wall']=float((folder/'wall.txt').read_text())
    item['peak']=int((folder/'cgroup.txt').read_text())/2**20
    assert item['peak']<3072
    item['byname']={case['name']:case for case in item['cases']}
    if name!='final-bypass':
        for scope,row in (old if name=='frozen' else limits).items():
            for m,v in row.items():
                case=item['byname'][scope.lower()+'_'+m]
                assert case['limit']==v and (case['status']=='pass')==(item['metrics'][scope][m]<=v)
        assert len(item['cohorts'])==12
    return item
runs={name:load(name) for name in ['frozen',*oracles,*controls.values()]}
for name in [*oracles,'frozen']:
    d=runs[name]
    assert d['reward']==1 and d['counts']['pass']==45 and d['wall']<=120
    assert d['byname']['replay_max_abs_diff_1e-5']['value']==0
    assert d['budgets']['combined_peak_rss_mib']<=3072
for x,y in [('frozen','dev1'),('dev1','dev2'),('fresh1','fresh2'),('stress1','stress2')]:
    assert runs[x]['metrics']==runs[y]['metrics']
    assert [d['metrics'] for d in runs[x]['cohorts']]==[d['metrics'] for d in runs[y]['cohorts']]
assert runs['dev1']['metrics']!=runs['fresh1']['metrics']!=runs['stress1']['metrics']
for n in ('dev2','fresh2','final-static'):
    saved=read(res/'first-receipts'/n/'results.json')
    assert saved['metrics']==runs[n]['metrics'] and saved['counts']==runs[n]['counts']
for k,n in controls.items():
    assert runs[n]['reward']==0
    if k!='standalone_bypass':
        assert all(runs[n]['families'][f]['fail']==0 for f in ['resource_and_budget','integrity_and_contract','determinism_and_replay'])
assert runs['final-bypass']['byname']['model_prefix_byte_check']['status']=='fail'
strong=runs[controls['strong_competent_baseline']]
assert all(strong['families']['regime_'+r]['fail']>=2 for r in ('wet','motion','overlap','rapid'))
def margin(n):
    return {scope:{m:100*(1-runs[n]['metrics'][scope][m]/v) for m,v in row.items()} for scope,row in limits.items()}
def bounds(n):
    vals=[v for row in margin(n).values() for v in row.values()]
    return [min(vals),max(vals)]
if __name__=='__main__':
    for n in oracles: print(n,bounds(n),runs[n]['wall'])
