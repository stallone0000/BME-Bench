"""Cross-check public thresholds, plane reductions, and individual verdicts."""
from stats import *
import ast,math,hashlib
task=Path('../../tasks')/Path.cwd().name
manifest=(logs/'task.sha256').read_text()
for line in manifest.splitlines():
    digest,rel=line.split('  ')
    assert hashlib.sha256((task/rel).read_bytes()).hexdigest()==digest
    if rel.startswith('environment/') or '/' not in rel:
        assert line in Path('PUBLIC-HANDOFF.md').read_text()
limits=json.loads((logs/'limits.json').read_text())
defs={stmt.targets[0].id:ast.literal_eval(stmt.value) for stmt in ast.parse((task/'tests/generator.py').read_text()).body
      if isinstance(stmt,ast.Assign) and stmt.targets[0].id in ('REGIMES','METRICS','SEED','CEILINGS','POOL_CEILINGS')}
assert defs['SEED']==seeds['dev1']
assert {**defs['CEILINGS'],'Pool':defs['POOL_CEILINGS']}==limits
contract=(task/'environment/CONTRACT.md').read_text()
assert '|Operating regime|'+'|'.join(defs['METRICS'])+'|' in contract
for k,vs in limits.items():
    assert '|'+k+'|'+''.join(f'{v:.6f}|' for v in vs) in contract
def rms(arr):
    return math.sqrt(sum(x*x for x in arr)/len(arr))
for j,lim in enumerate(limits['Pool']):
    assert lim<rms([limits[r][j] for r in defs['REGIMES']])
print('All frozen files, public digests and ceilings agree. All six pool limits independently constrain acceptance.')
if __name__=='__main__' and __import__('sys').argv[1:]:
    assert len(set(seeds.values()))==4
    status=json.loads(Path('A-STATUS.json').read_text())
    for n in names:
        d=read(n)
        assert d['reward']==float(all(c['passed'] for c in d['cases']))==float(n in seeds)
        assert d['reward']==status['oracle_runs' if n in seeds else 'controls'][n]
        for m in defs['METRICS']:
            pool=rms([d['summary_metrics'][r][m]['value'] for r in defs['REGIMES']])
            assert math.isclose(d['summary_metrics']['Pool'][m]['value'],pool,rel_tol=1e-14)
        assert all(c['passed']==(c['value']<=c['limit']) for c in d['cases'][11:])
        assert (logs/(n+'.log')).read_text().rstrip().endswith('reward '+str(d['reward']))
        print(n,'OK')
