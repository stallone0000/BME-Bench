from pathlib import Path
import json,hashlib,math,statistics,sys,re
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
base=a/'runs/r2'
original=Path(json.loads((a/'HARBOR-SOL62M-R1.json').read_text())['attempts'][0]['trial_dir'])/'verifier'
controls=['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
axes=['tracking','intrinsic_shape','volume_ratio','reconstruction','velocity']
table=[list(map(float,line.split('|')[3:8])) for line in (t/'environment/CONTRACT.md').read_text().splitlines() if re.match(r'^\| (Tracking |Volume ratio |Intrinsic shape |Reconstruction |Velocity )',line)]
assert len(table)==5
def load(p):return json.loads((p/'results.json').read_text())
def cases(d):return {c['name']:c['detail'] for c in d['cases'] if c['name']!='resource_and_time_budget'}
def check_original():
    old=load(original)
    replay=load(base/'original')
    assert old['counts']==replay['counts']=={'total':86,'pass':86,'fail':0}
    assert cases(old)==cases(replay)
    assert (base/'original/sources').read_bytes()==(base/'r1_winner/sources').read_bytes()
    print('All archived results reproduced except timing/RSS excluded from equality')
def check(name):
    p=base/name
    oracle=name.startswith(('dev','fresh','population','transfer'))
    src=t/'solution' if oracle else t/'environment' if name=='nop' else a/'a-controls'/name
    for entry in (p/'sources').read_text().splitlines():
        h,f=entry.split()
        assert h==hashlib.sha256((src/f).read_bytes()).hexdigest()
    for entry in (p/'tests.sha256').read_text().splitlines():
        h,f=entry.split()
        b=(t/f.lstrip('/')).read_bytes()
        if name.startswith('fresh') and f.endswith('phantom_suite.py'):
            b=re.sub(rb'(?m)^SEED = [0-9]+',b'SEED = '+(a/'holdout2.seed').read_bytes().strip(),b)
        if name.startswith('population') and f.endswith('phantom_suite.py'):
            roots=json.loads((base/'population/roots.json').read_text())
            b=re.sub(rb'(?m)^PANEL = .*$',f'PANEL = {tuple(roots[:3])}'.encode(),b)
            b=re.sub(rb'(?m)^SEED = [0-9]+',f'SEED = {roots[3]}'.encode(),b)
        if name.startswith('transfer') and f.endswith('phantom_suite.py'):
            target=(base/'transfer/tests/phantom_suite.py').read_bytes()
            assert b.split(b'PANEL =')[0]==target.split(b'PANEL =')[0]
            boundary=b'    j_min, j_max = check_jacobian_path(spatial,d_true)'
            assert b.split(boundary)[1]==target.split(boundary)[1]
            b=target
        assert h==hashlib.sha256(b).hexdigest(),(f,h)
    d=load(p)
    assert float((p/'reward.txt').read_text())==float(oracle)
    v=cases(d)
    rows=d['cases'][-25:]
    assert len(d['cases'])==86 and d['families']['submission_integrity']['pass']==3
    assert v['native_handle_used_every_sequence']['sequences_run']==24
    assert v['determinism_and_no_cross_case_leak']==dict(max_diff_d=0,max_diff_s=0,max_diff_a=0)
    if name!='nop':
        for fam in ['native_operator_probes','fitted_geometry_native_checks']:
            assert d['families'][fam]['fail']==0
    if name not in ['nop','standalone_bypass']:
        assert d['families']['runtime_isolation_and_anti_bypass']['fail']==0
    stats=[]
    for i,axis in enumerate(axes):
        samples=[]
        for k in range(4):
            row=rows[5*k+i]
            assert row['name']==axis+'_q_weighted'
            z=row['detail']
            samples.extend(z['per_seq_raw'])
            val=math.sqrt(statistics.mean((q*r)**2 for q,r in zip(z['per_seq_Q'],z['per_seq_raw'])))
            assert abs(val-z['value'])<1e-11 and table[i][k+1]==z['ceiling']
        pooled=rows[20+i]['detail']
        assert abs(statistics.mean(samples)-pooled['value'])<1e-11 and table[i][0]==pooled['ceiling']
    for row in rows:
        z=row['detail']
        h=100*(1-z['value']/z['ceiling'])
        assert row['passed']==(h>=0)
        stats.append(h)
    failed=[sum(not r['passed'] for r in rows[i:i+5]) for i in range(0,25,5)]
    elapsed=d['summary']['verifier_sec']
    print(name,d['counts'],elapsed,'s',failed,('%.3f to %.3f'%(min(stats),max(stats))) if oracle else '')
    if oracle:
        assert d['counts']['pass']==86
        if name.startswith(('dev','fresh')):
            assert min(stats)>=15 and max(stats)<=24
        assert elapsed<=300 and d['summary']['worker_wall_sec']<=285
    else:
        assert min(failed)>0
    return v
if __name__=='__main__':
    check_original()
    for name in controls:check(name)
    for split in ['dev','fresh']:
        assert check(split+'1')==check(split+'2')
    assert check('population')==check('population2')
    assert check('transfer')==check('transfer2')
