"""Recheck frozen task, replay, margins and all required contrasts from Docker outputs."""
import hashlib
import json
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
task = root.parents[2]/"tasks"/root.parent.name
for line in (root/"frozen.sha256").read_text().splitlines():
    expected, name = line.split()
    assert hashlib.sha256((task/name).read_bytes()).hexdigest() == expected, name

def result(name):
    return json.loads((root/(name+'.json')).read_text())

def scores(r):
    return [{k:v for k,v in row.items() if k!='elapsed_sec'} for row in r['cohorts']]

archived = result('original-winner')
raw = (root/'replay-r0.log').read_text()
replay = json.loads(raw[raw.index('{'):])
assert archived['reward'] == replay['reward'] == 1 and scores(archived)==scores(replay)
print("Archived replay matched",len(scores(replay)),"cohorts")
axis = ['location','shared','restricted','reversed','null','spurious']
lines = [l for l in (task/'environment/CONTRACT.md').read_text().splitlines() if l.startswith('|')]
limits = dict(zip(axis, [list(map(float,l.split('|')[2:4])) for l in lines[-6:]]))
for kind in ('dev','fresh'):
    r,s = [result(kind+n) for n in '12']
    assert scores(r)==scores(s) and len(scores(r))==24
    for run in (r,s):
        assert run['reward']==1 and run['counts']['pass']==57
        assert run['cases'][-1]['metrics']['elapsed_sec']<=100
        assert .76 <= run['cases'][-2]['metrics']['peak_rss_mib']/384 <= .85
    print(kind,"matches exactly")
    for a in axis:
        groups = {}
        for row in scores(r):
            groups.setdefault(row['family'],[]).append(row[a])
        assert len(groups)==6 and all(len(g)==4 for g in groups.values())
        vals = list(map(mean,groups.values()))
        for stat,num,lim in zip(['pool','worst'],[mean(vals),max(vals)],limits[a]):
            measured = next(c['metrics'] for c in r['cases'] if c['name']==f'sla_{a}_{stat}')
            assert lim==measured['limit'] and abs(num-measured[stat])<1e-12
            hr = 1-num/lim
            print(a,stat,num,lim,hr)
            assert .15 <= hr <= .24
for name in ['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']:
    r=result(name)
    assert r['reward']==0 and 'verifier_wrapper' not in r['families']
    if name in ['r0_winner','strong_competent_baseline','decoupled_or_static']:
        assert len(r["cohorts"])==24
        assert r['families']['regime_ceilings']['fail']>=4
        assert r['families']['resource_budget']['pass']==2
        assert r['families']['integrity_and_anti_bypass']['fail']==0
    if name=='standalone_bypass':
        assert any(c['name']=='exact_bytes_bridge.py' and not c['pass'] for c in r['cases'])
        assert '(36, 2, 6)' in (root/'standalone_bypass.log').read_text()
    if name=='nop':
        assert 'NotImplementedError' in (root/'nop.log').read_text()
    print(name, r['counts'])
# Private fixture seeds must not intersect the development set.
fresh = int((root/'fresh.seed').read_text())
def seeds(base):
    return {base + i + j*78_006_981 for i in range(12) for j in range(2)}
assert not seeds(fresh) & seeds(5290163)
for pilot in [2668007896,6089305,3930363252,591385464]:
    assert not seeds(fresh) & seeds(pilot)
for name in ['r0_winner','strong_competent_baseline']:
    r = result(name)
    failed = {c['name'] for c in r['cases'] if not c['pass']}
    assert all('sla_'+a+'_'+s in failed for a in ['location','shared','restricted','reversed','spurious'] for s in ['pool','worst'])
    assert r['families']['regime_ceilings']['fail']==6
    assert r['families']['boundary_and_invariance']['fail']==0
print("No seed overlap. Both challenge solvers failed across all six regimes.")
