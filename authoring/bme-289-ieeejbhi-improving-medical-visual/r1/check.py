from pathlib import Path
import hashlib, json,sys,re
def result(run):
    return json.loads(Path(run+'.json').read_text())
def values(run):
    r=result(run)
    return {k:[r['pooled_metrics'][k],r['max_regime_metrics'][k]['value']] for k in r['thresholds']}
def headrooms(run):
    r=result(run)
    return {k:[100*(1-x/t) for x,t in zip(v,r['thresholds'][k].values())] for k,v in values(run).items()}
def failed(run):
    r=result(run)
    return {name[:3]:[k for k,v in reg['mean'].items() if v>r['thresholds'][k]['max_regime']] for name,reg in r['regimes'].items()}
def digest(run):
    return hashlib.sha256(json.dumps(result(run)['regimes'],sort_keys=True).encode()).hexdigest()
def wall(run):
    m,s=re.search(r'real\s+(\d+)m([0-9.]+)s',Path(run+'.log').read_text()).groups()
    return int(m)*60+float(s)
controls=['winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
oracles=['dev1','dev2','fresh1','fresh2']
if __name__=='__main__':
    for run in sys.argv[1:] or oracles+controls:
        r=result(run)
        print(run,r['reward'],r['counts'],wall(run))
        if run in oracles:
            print(digest(run))
            for k,v in headrooms(run).items():
                print(k,*(round(x,3) for x in v))
        else:
            print(failed(run))
    if len(sys.argv)==1:
        for run in oracles:
            assert result(run)['reward']==1 and wall(run)*4<=575
            assert all(15<=x<=24 for pair in headrooms(run).values() for x in pair)
        for run in controls:
            assert result(run)['reward']==0
            if run in controls[:3]:
                assert len(failed(run))==6 and sum(bool(v) for v in failed(run).values())>=4
                assert all(c['passed'] for c in result(run)['cases'][:12])
        assert digest('dev1')==digest('dev2')!=digest('fresh1')==digest('fresh2')
        assert all(result(run)['thresholds']==result('dev1')['thresholds'] for run in oracles+controls)
        print('All gates passed')
