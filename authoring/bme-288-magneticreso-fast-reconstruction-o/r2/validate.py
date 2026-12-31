import ast,json,hashlib,re,sys
from pathlib import Path
d=Path(__file__).resolve().parent
a=d.parent
t=d.parents[2]/'tasks'/a.name
limits=json.loads((d/'limits.json').read_text())
contract=(t/'environment/CONTRACT.md').read_text()
constants={node.targets[0].id:ast.literal_eval(node.value)
 for node in ast.parse((t/'tests/verify_suite.py').read_text()).body
 if isinstance(node,ast.Assign) and node.targets[0].id in ("CEILINGS","AXES","EXPECTED_HASHES","SUITE_TIMEOUT_SEC")}
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def lint():
    for name,expected in constants['EXPECTED_HASHES'].items():assert digest(t/'environment'/name)==expected
    for name,row in limits.items():
        public=next(x for x in contract.splitlines() if x.startswith('| '+name+' |'))
        assert [float(x) for x in public.split('|')[2:-1]]==row
        assert constants['CEILINGS'][name]==tuple(row)
    for i in range(5):
        assert limits['Pooled'][i]<sum(v[i] for k,v in limits.items() if k!='Pooled')/6
    print("35 public limits match, all pooled limits independently binding")
    paths=[]
    for p in sorted(t.rglob('*')):
        assert not p.is_symlink() and not p.name.startswith('.')
        if not p.is_file():continue
        assert p.suffix in ('.md','.toml','.py','.sh') or p.name=='Dockerfile'
        leak=re.search(r'https?://|github|arxiv|doi\b|mobile.grappa|linym20|2511\.06257|mrm\.70575|Yimeng|Cauley|Setsompop|magnetic resonance in medicine|/data/shared|/home/|spark-7873|labdata|hongyisen|shiqilong|zhousongtang|hf-mirror|modelscope|tsinghua|pypi\.tuna|mirrors\.',str(p.relative_to(t))+'\n'+p.read_text(),re.I)
        assert not leak,(p,leak)
        paths.append(p)
    print('Text and anonymity checks passed for',len(paths),'files')
    return paths
def read(name):
    log=(d/(name+'.log')).read_text()
    r=json.loads((d/(name+'.json')).read_text())
    assert r==json.loads(log[log.index('\n{')+1:])
    assert float(log.split('\n{')[0].splitlines()[-1])==r['reward']
    assert (r['counts']['fail']==0)==bool(r['reward'])
    for k,v in r['scores'].items():
        assert list(v)==list(constants['AXES'])
        for i,(ax,val) in enumerate(v.items()):
            c=next(c for c in r['cases'] if c['name']==k+'_'+ax.lower().replace(' ','_'))
            assert c['metrics']['value']==val and c['metrics']['limit']==limits[k][i]
            assert c['passed']==(val<=limits[k][i])
    return r
def failed(r):
    return [c['name'] for c in r['cases'] if not c['passed']]
def regimes(r):
    return {c['family'] for c in r['cases'] if c['family'].startswith('regime_') and not c['passed'] and 'value' in c.get('metrics',{})}
def margins(r):
    return [100*(1-v/m) for k,row in r['scores'].items() for v,m in zip(row.values(),limits[k])]
def check():
    lint()
    for n in ['oracle_dev','oracle_fresh']:
        r=read(n)
        for run in [n,n+'2']:
            s=read(run)
            m=margins(s)
            print(run,min(m),max(m),540/s['elapsed_sec'])
            assert s['reward']==1 and s['counts']['total']==46
            assert len(m)==35 and min(m)>=15 and max(m)<=24
            assert s['elapsed_sec']<=135
            assert s['scores']==r['scores']
            assert next(c for c in s['cases'] if c['name']=='repeat_scan_determinism')['detail']=='max_df=0.000e+00, max_db=0.000e+00'
    for n in ['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']:
        r=read(n)
        print(n,len(regimes(r)),r['counts'],failed(r)[:8])
        assert r['reward']==0 and r['counts']['total']==46 and r['families']['integrity_and_boundary']['fail']==0
        if n in ['r1_winner','strong_competent_baseline','decoupled_or_static']:
            assert len(r['scores'])==7 and len(regimes(r))>=4 and r['families']['independent_probe']['fail']==0
            assert not set(failed(r)) & {'all_96_scans_completed','repeat_scan_determinism','worker_clean_eof_shutdown','suite_wall_budget','memory_budget_vmhwm'}
        if n=='strong_competent_baseline':
            assert r['families']['worker_execution_and_limits']['fail']==0 and r['families']['pooled_slas']['fail']>=2
        if n=='standalone_bypass':
            assert failed(r)==['calibrate_calls_estimate_and_matches'] and r['scores']==read('oracle_dev')['scores']
    assert failed(read("uncorrelated_readout"))==["physical_and_noise_bounds"]
    assert all(x.endswith("_noise_gain") for x in failed(read("low_ridge")))
    assert read("low_ridge")["reward"]==0 and read("high_ridge")["reward"]==0
    assert 'Pooled_detail' in failed(read("high_ridge"))
    for log in ['audit.log','audit-fresh.log']:
        audit=(d/log).read_text()
        assert "Scans checked 96" in audit and "PASS geometry" in audit
    for line in (d/'prevalidation.sha256').read_text().splitlines():
        sha,f=line.split()
        assert digest(t/f)==sha
    for line in (d/'replay.log').read_text().splitlines():
        sha,f=line.split()
        assert digest(a/'a-controls/r1_winner'/f)==sha
    print('All checks passed')
if __name__=='__main__':
    if sys.argv[1:]:
        lint()
        for name in sys.argv[1:]:
            r=read(name)
            m=margins(r)
            print(name,r['elapsed_sec'],r['reward'],min(m),max(m))
            print([(c['name'],round(c['metrics']['headroom_pct'],2)) for c in r['cases'] if 'headroom_pct' in c.get('metrics',{}) and not 15<=c['metrics']['headroom_pct']<=24])
    else: check()
