"""Check the repair receipts against the frozen public, solution and verifier files."""
from summarize_repair import root,axes,read,margins,failed
import hashlib,json,re,tomllib
from pathlib import Path
from datetime import datetime
a=root.parent
t=a.parents[1]/'tasks'/a.name
def manifest(lines):
    for line in lines:
        h,name=line.split()
        assert hashlib.sha256((t/name).read_bytes()).hexdigest()==h,name
manifest((root/'frozen.sha256').read_text().splitlines())
manifest((a/'PUBLIC-HANDOFF.md').read_text().split('```text\n')[1].split('```')[0].splitlines())
engine=(t/'tests/grader.cpp').read_text()
limits=[[float(x) for x in r.split('|')[2:-1]] for r in (t/'environment/CONTRACT.md').read_text().splitlines() if r.startswith('| ') and 'Scope' not in r]
assert len(limits)==11 and all(len(l)==5 for l in limits)
assert sum(limits,[])==list(map(float,re.findall(r'0\.\d+',engine.split('double CEILINGS')[1].split('};')[0])))
assert sum(map(int,re.search(r'SCORED_CALLS\[PANELS\] = \{(.*?)\}',engine)[1].split(',')))==144000
assert tomllib.loads((t/'task.toml').read_text())['verifier']['timeout_sec']==600
assert read('original')['counts']['pass']==50
assert read('original')['metrics']==json.loads((a/'b-controls/r2/logs_ref_exact/results.json').read_text())['metrics']
seed=(root/'fresh.seed').read_text().strip()
assert seed not in engine and seed!=(root/'pilot.seed').read_text().strip()
assert (root/'fresh.seed').stat().st_mtime_ns >= (root/'frozen.sha256').stat().st_mtime_ns
def check(label,reward):
    d=read(label)
    assert float((root/label/'reward.txt').read_text())==reward
    assert d['counts']['total']==78 and (d['counts']['pass']==78)==bool(reward)
    assert [[r[k+'_ceiling'] for k in axes] for r in d['metrics'].values()]==limits
    return d
def runtime(label):
    log=(root/label/'run.log').read_text()
    m,s=re.search(r'real\s+(\d+)m(\S+)s',log).groups()
    return 60*int(m)+float(s),int(log.splitlines()[-2])
oracle=['dev1','dev2','fresh1','fresh2']
ctrl=['nop','standalone_bypass','decoupled_or_static','r1_winner','joint_map','strong_competent_baseline','map_order']
factors=[]
for label in oracle:
    d=check(label,1)
    if label.startswith('fresh'):
        assert (root/label/'validation.cpp').read_text()==engine.replace('0x7A91C3E5',seed)
    v=margins(d).values()
    wall,peak=runtime(label)
    worst=max(d['timings_sec'].values())
    assert wall<=120 and peak<=3*2**30 and worst<=25
    factors.extend([100/worst,600/wall])
    print(label,'78/78',min(v),max(v),'wall',wall,'slowest panel',worst,'peak bytes',peak)
    assert 15<=min(v)<=max(v)<=24
assert read('dev1')['metrics']==read('dev2')['metrics']!=read('fresh1')['metrics']==read('fresh2')['metrics']
for scope,x in read('dev1')['metrics'].items():
    for k in axes:
        assert abs(x[k]-read('sizing')['metrics'][scope][k])<1e-10
        assert abs(x[k+'_ceiling']-(read('sizing')['metrics'][scope][k]+read('pilot2')['metrics'][scope][k])/1.61)<=5.01e-9
for label in ctrl:
    d=check(label,0)
    if label=='nop':
        assert all('premature EOF' in c['detail'] for c in d['cases'] if c['id'].endswith('exec_format'))
    else:
        assert all(c['pass'] for c in d['cases'] if c['id'].endswith(('exec_format','repeatability')))
    by_scope=failed(d)
    if label in ('strong_competent_baseline','map_order','joint_map'):
        assert all(c['pass'] for c in d['cases'] if c['id'].endswith('conservation'))
    print(label,d['counts']['pass'],'passed, violations',sum(map(len,by_scope.values())),'regimes',sum(bool(v) for k,v in by_scope.items() if k!='pooled'))
    if label in ('strong_competent_baseline','joint_map'):
        assert len({axis for k,v in by_scope.items() if k!='pooled' for axis in v})>=2
        assert sum(bool(v) for k,v in by_scope.items() if k!='pooled')>=4
def trial(label):
    return next((root/'harbor'/label).glob('*/result.json'))
for label,reward in [('oracle',1),('nop',0)]:
    r=json.loads(trial(label).read_text())
    assert r['exception_info'] is None and r['verifier_result']['rewards']['reward']==reward
    v=r['verifier']
    sec=(datetime.fromisoformat(v['finished_at'])-datetime.fromisoformat(v['started_at'])).total_seconds()
    assert sec<=120
    if label=='oracle':
        assert json.loads((trial(label).parent/'verifier/results.json').read_text())['metrics']==read('dev1')['metrics']
        factors.append(600/sec)
    print('Harbor',label,reward,sec)
assert min(factors)>=4
print('minimum runtime factor',min(factors))
