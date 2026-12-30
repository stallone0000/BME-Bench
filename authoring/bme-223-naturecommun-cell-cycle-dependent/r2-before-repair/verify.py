"""Verify Round 2 delivery from saved ARM64 Docker runs."""
import json, hashlib, re
from pathlib import Path
root=Path(__file__).resolve().parent
task=root.parents[1]/'tasks'/root.name
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
for line in (root/'frozen.sha256').read_text().splitlines():
    digest,path=line.split()
    assert sha(Path(path))==digest
assert sha(root/'a-controls/r1_winner/genome.cpp')=='00fc8653200a067de9326ffacecaad3299c784c37ee52d2445a7be98bc4853cb'
for line in (root/'PUBLIC-HANDOFF.md').read_text().split('```text\n')[1].split('```')[0].splitlines():
    digest,path=line.split()
    assert sha(task/path)==digest
engine=(task/'tests/grader.cpp').read_text()
contract=(task/'environment/CONTRACT.md').read_text()
limits=[[float(x) for x in r.split('|')[2:-1]] for r in contract.splitlines() if r.startswith('| ') and 'Scope' not in r]
assert len(limits)==7 and all(len(r)==5 for r in limits)
assert [float(x) for x in re.findall(r'0\.\d+',engine.split('double CEIL')[1].split('};')[0])]==sum(limits,[])
assert json.loads((task/'tests/test.sh').read_text().split('POOLED_CEILINGS = ')[1].splitlines()[0])==limits[0]
assert 'i < 9000;' in engine
def read(directory,reward):
    assert float((directory/'reward.txt').read_text())==reward
    d=json.loads((directory/'results.json').read_text())
    assert d['reward']==reward
    return d
def load(name,reward):
    d=read(root/'runs'/name,reward)
    assert len(d['cases'])==51 and (d['counts']['pass']==51)==bool(reward)
    return d
def scores(d):
    return [c['detail']['loss'] for c in d['cases'] if 'loss' in c['detail']]
arch=read(root/'runs/archived',1)
recorded=read(root.parents[1]/'synth/harbor-jobs/bme-sol-bme-223-naturecommun-cel-r1-a1-1798632056/bme-223-naturecommun-cell-cycle__7AnKjiW/verifier',1)
assert scores(arch)==scores(recorded) and len(scores(arch))==35
print('R1 archive 45/45, all 35 scores match')
margins=[]
ratios=[]
labels=['dev1','dev2','fresh1','fresh2']
for label in labels:
    run=root/'runs'/label
    d=load(label,1)
    if label.startswith('fresh'):
        seed=(root/'validation.seed').read_text().strip()
        assert seed not in engine and engine.replace('0x58d6bb97092234afULL',seed)==(run/'validation.cpp').read_text()
    vals=scores(d)
    assert len(vals)==35
    cells=[100*(1-v/k) for v,k in zip(vals,sum(limits[1:]+limits[:1],[]))]
    assert all(15<=x<=24 for x in cells)
    margins+=cells
    panel=max(c['detail'].get('wall_sec',0) for c in d['cases'])
    build=d['cases'][1]['detail']['build_sec']
    m,s=re.search(r'real\s+(\d+)m(\S+)s',(run/'run.log').read_text()).groups()
    total=int(m)*60+float(s)
    ratios.extend([100/panel,600/total,120/build])
    assert min(ratios)>=4
    print(label,'51/51','headroom',min(cells),max(cells),'total',total,'max panel',panel,'max residual',max(c['detail'].get('residual',0) for c in d['cases']))
assert scores(load('dev1',1))==scores(load('dev2',1))!=scores(load('fresh1',1))==scores(load('fresh2',1))
controls=['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
for label in controls:
    d=load(label,0)
    assert d['families']['integrity_and_build']['passed']
    violated=[c for c in d['cases'] if not c['passed'] and 'loss' in c['detail']]
    failures=set(c['family'] for c in violated)-{'pooled'}
    if label!='nop':
        assert len(scores(d))==35 and len(failures)>=4
        assert all(c['passed'] for c in d['cases'] if c['name'].endswith(('_run','repeatability')))
    else: assert all('EOF' in c['detail']['format_error'] for c in d['cases'] if c['name'].endswith('_run'))
    if label=='strong_competent_baseline':
        assert all(c['passed'] for c in d['cases'] if c['name'].endswith(('_inventory','boundary_stress')))
        strong=len(failures)
    print(label,'0.0','metrics failed',len(violated),'scored panels failed',len(failures),'pooled',scores(d)[-5:])
print('min runtime factor',min(ratios))
