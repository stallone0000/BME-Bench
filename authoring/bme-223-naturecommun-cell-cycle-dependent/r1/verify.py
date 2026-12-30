"""Cross-check the Round 1 evidence and numerical contract from this directory."""
import json, re, hashlib
from pathlib import Path
base=Path(__file__).resolve().parent
task=base.parents[1]/'tasks'/base.name
def load(name,reward):
    run=base/'runs'/name
    assert float((run/'reward.txt').read_text())==reward, name
    data=json.loads((run/'results.json').read_text())
    assert data['overall_pass']==bool(reward)
    return data
contract=(task/'environment/CONTRACT.md').read_text()
limits=[[float(x) for x in row.split('|')[2:-1]] for row in [x for x in contract.splitlines() if x.startswith('|')][2:]]
engine=(task/'tests/verify_engine.cpp').read_text()
assert [float(x) for x in re.findall(r'0\.\d+',engine.split('constexpr double CEIL_POOLED')[1].split('const char*')[0])]==sum(limits,[])
assert len(limits)==7 and all(len(x)==5 for x in limits)
assert hashlib.sha256((base/'a-controls/r0_winner/genome.cpp').read_bytes()).hexdigest()=='98234992ee115d69b7de96089fe81d69daedcf3be9fc1254bbd2b53451b25f77'
assert load('archived',1)['counts']['pass']==14
def profile(data):
    return [list(c['metrics'].values()) for c in data['cases'][:6]]
for label in ['dev1','dev2','fresh2','fresh3']:
    run=base/'runs'/label
    d=load(label,1)
    assert d['counts']['pass']==8 and d['calls_per_panel']==2000
    if label.startswith('fresh'):
        alt=(base/'validation.seed').read_text().strip()
        assert engine.replace('0x497bae27360aad38ULL',alt)==(run/'validation.cpp').read_text()
        assert alt not in engine
    values=[[x['value'] for x in d['pooled'].values()]]+profile(d)
    margins=[[100*(1-val/lim) for val,lim in zip(row,cap)] for row,cap in zip(values,limits)]
    worst=[min(col) for col in zip(*margins[1:])]
    assert all(15<=x<28 for x in sum(margins,[]))
    assert max(worst+margins[0])<=24
    seconds=max(c['elapsed_sec'] for c in d['cases'][:6])
    minutes,secs=re.search(r'real\s+(\d+)m([.\d]+)s',(run/'run.log').read_text()).groups()
    total=60*int(minutes)+float(secs)
    assert 600/total>=4 and 65/seconds>=4
    print(label, 'pooled',*[round(x,3) for x in margins[0]],'worst',*[round(x,3) for x in worst],'max slack',round(max(sum(margins,[])),3),'wall',total,'slowest panel',seconds)
for a,b in [('dev1','dev2'),('fresh2','fresh3')]:
    assert profile(load(a,1))==profile(load(b,1))
assert profile(load('dev1',1))!=profile(load('fresh2',1))
for name in ['r0_raw','r0_winner','strong_competent_baseline','strong_final','decoupled_or_static','standalone_bypass','nop']:
    d=load(name,0)
    fails=[c['name'] for c in d['cases'][:6] if not c['pass']]
    assert len(fails)>=4
    assert len(d['cases'])==8
    if name not in {'nop','r0_raw'}:
        assert d['cases'][-1]['pass'] and not any(c['error'] for c in d['cases'][:6])
    print(name,'0.0',','.join(fails))
assert profile(load('strong_final',0))==profile(load('strong_competent_baseline',0))
