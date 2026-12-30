"""Recompute all decisions from the Docker receipts and match the public limits."""
from margins import *
import hashlib
from math import isclose

def digest(data):
    return hashlib.sha256(data).hexdigest()

contract=(task/'environment/CONTRACT.md').read_text()
rows=[l.split('|')[2:-1] for l in contract.splitlines() if l.startswith('| ') and ('maximum' in l or 'Pooled mean' in l)]
assert [[float(v) for v in r] for r in rows]==list(limits.values())
seeds={'validation':(root/'unseen.seed').read_text().strip(), 'stress':'2242913000,33037157'}
h=digest(contract.encode())
assert seeds['validation']==f'{int(h[:8],16)},{int(h[8:16],16)}'
for line in (root/'frozen.sha256').read_text().splitlines():
    checksum,name=line.split()
    assert digest((task/name).read_bytes())==checksum,name
modes=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
oracles=[f'{s}-{i}' for s in ['dev',*seeds] for i in [1,2]]
stats={}
ids={}
for mode in oracles+modes:
    loc=root/'final'/mode
    data=json.loads((loc/'results.json').read_text())
    reward=float((loc/'reward.txt').read_text())
    oracle=mode in oracles
    assert reward==float(oracle) and data['seconds'] < (150 if oracle else 600)
    assert int((loc/'memory').read_text())<3*1024**3
    hashes={path:h for h,path in (line.split() for line in (loc/'hashes').read_text().splitlines())}
    for f in (task/'tests').iterdir():
        content=f.read_bytes()
        if mode.split('-')[0] in seeds and f.name=='scans.py':
            seed=seeds[mode.split('-')[0]]
            content=content.replace(b'SEED = 131881,3347227629',f'SEED = {seed}'.encode())
        assert hashes['/tests/'+f.name]==digest(content),(mode,f)
    for f in (task/'environment').glob('*.py'):
        content=f.read_bytes()
        if f.stem in ('SAKE','sampling'):
            if mode=='r0_winner':
                content=(root.parent/'a-controls'/mode/f.name).read_bytes()
            elif oracle or mode in modes[1:3]:
                path=task/'solution' if oracle else root.parent/'a-controls'/mode
                marker=b'# Editable implementation below\n'
                content=content.split(marker)[0]+marker+(path/(f.stem+'.inc')).read_bytes()
        assert hashes['/workspace/'+f.name]==digest(content),(mode,f)
    assert len(data['cases'])==26 and data['families']['repeat']['pass']==1
    scans=[r for r in data['cases'] if r['family'] in worst]
    assert len(scans)==24 and len(set(r['id'] for r in scans))==24
    ids[mode]=[(r['id'],r['digest'],r['metrics']) for r in scans]
    for row in scans+[data['cases'][-1]]:
        assert list(row['metrics'])==names
        fail=[k for k,v,cap in zip(names,row['metrics'].values(),limits[row['family']]) if v>cap]
        assert row['failures']==fail and row['passed']==(not fail)
    for k in names:
        assert isclose(sum(r['metrics'][k] for r in scans)/24,data['cases'][-1]['metrics'][k],abs_tol=1e-12)
    groups={g:sum(not r['passed'] for r in scans if r['family']==g) for g in worst}
    if not oracle: assert all(groups.values())
    else:
        reserves=headroom('final/'+mode)
        assert all(15<=v<=24 for vals in reserves.values() for v in vals),reserves
    stats[mode]=[reward,data['counts']['pass'],groups,data['cases'][-1]['failures'],data['seconds'],int((loc/'memory').read_text())]
for g in ['dev',*seeds]:
    assert ids[g+'-1']==ids[g+'-2']
assert all(x[1]!=y[1] for x,y in zip(ids['dev-1'],ids['validation-1']))
assert ids['standalone_bypass']==ids['nop']
assert (root/'identity.log').read_text().startswith('20 20 20 ')
assert len((root/'final-probe.log').read_text().splitlines())==24
assert (root/'final-smoke.log').read_text().splitlines()==['interface OK']*2
(root/'final/summary.json').write_text(json.dumps(stats,indent=2)+'\n')
print('All execution receipts, file hashes, pooled and per-protocol limits, margins, replay and controls verified.')
