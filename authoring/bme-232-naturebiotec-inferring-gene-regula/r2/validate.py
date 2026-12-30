"""Check frozen files, seed-only replication, loss tables and control evidence."""
from pathlib import Path
import hashlib,json,re,ast
r=Path(__file__).resolve().parent
a=r.parent
t=a.parents[1]/'tasks'/a.name
def verify(manifest,base):
    for line in manifest.read_text().splitlines():
        h,name=line.split()
        assert hashlib.sha256((base/name).read_bytes()).hexdigest()==h,name
def load(name):
    v=json.loads((r/name/'results.json').read_text())
    assert float((r/name/'reward.txt').read_text())==v['reward']
    return v
def losses(v):
    return {c['id']:c['details']['loss'] for c in v['cases'] if 'loss' in c['details']}
def margins(v):
    return [100*(1.-c['details']['loss']/c['details']['limit']) for c in v['cases'] if 'loss' in c['details']]
def failures(v):
    return [sum(not c['pass'] for c in v['cases'] if 'loss' in c['details'] and c['family'].startswith('F'+str(i))) for i in range(4,9)]
def seeds(s):
    return list(ast.literal_eval(s.split('REGIME_SEEDS = ')[1].split('\n\n')[0]).values())
def check():
    verify(r/'frozen.sha256',t)
    verify(r/'control-hashes.sha256',a/'a-controls')
    verify(a/'a-controls/r1_winner/SHA256SUMS',a/'a-controls/r1_winner')
    tr=Path(json.loads((a/'HARBOR-SOL62M-R1.json').read_text())['attempts'][0]['trial_dir'])
    original=json.loads((tr/'verifier/results.json').read_text())
    replay=load('archived')
    assert replay['reward']==original['reward']==1.0
    assert len(losses(replay))==25 and losses(replay)==losses(original)
    print('R1 trial and replay identical on all 25 published losses.')
    s=(t/'tests/verify_worker.py').read_text()
    h=(r/'fresh-tests/verify_worker.py').read_text()
    assert (t/'tests/test.sh').read_bytes()==(r/'fresh-tests/test.sh').read_bytes()
    assert len(set(seeds(s)+seeds(h)))==8
    for x,y in zip(seeds(s),seeds(h)):
        s=s.replace(str(x),str(y))
    assert s==h
    caps=[float(x) for row in (t/'environment/CONTRACT.md').read_text().splitlines() if row.startswith(('| Regime','| Pooled')) for x in row.split('|')[2:-1]]
    assert len(caps)==25
    assert all(caps[20+i] < sum(caps[i:20:5])/4 for i in range(5))
    for panel in ('dev','validation'):
        v,w=[load(panel+'-'+str(n)) for n in (1,2)]
        assert losses(v)==losses(w)
        for x in (v,w):
            assert x['reward']==1.0 and x['counts']['pass']==45 and x['elapsed_sec']<=145
            assert [c['details']['limit'] for c in x['cases'] if 'loss' in c['details']]==caps
            assert sum(c['details'].get('live_shapley_calls',0) for c in x['cases'])==30720
            m=margins(x)
            print(panel,x['elapsed_sec'],min(m),max(m))
            assert min(m)>=15 and max(m)<=24
    for name in ('r1_winner','strong_competent_baseline','decoupled_or_static','greedy','standalone_bypass','nop'):
        v=load(name)
        assert v['reward']==0 and v['counts']['total']==45
        print(name,v['counts'],failures(v))
        if name not in ('nop','standalone_bypass'):
            assert all(c['pass'] for c in v['cases'] if 'loss' not in c['details'])
            assert [c['details']['limit'] for c in v['cases'] if 'loss' in c['details']]==caps
            assert all(f>0 for f in failures(v))
    assert 'Standalone prediction OK' in (r/'standalone_bypass/console').read_text()
    print('Verified.')
if __name__=='__main__': check()
