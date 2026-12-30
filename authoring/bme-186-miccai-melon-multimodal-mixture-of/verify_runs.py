"""Validate the retained records and frozen task bytes before sign-off."""
from summarize import read
from margins import table
from pathlib import Path
import hashlib,json,math,statistics
a=Path(__file__).resolve().parent
task=a.parents[1]/'tasks'/a.name
logs=a/'r1/final'
controls=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']

def metrics(c):
    return {x['name']:x['details']['metrics'] for x in c if 'metrics' in x['details']}
def checks(name):
    d,r,c=read(logs/(name+'.log'))
    assert len(c)==12 and d['counts']['total']==23,(name,d['counts'])
    print(name,r,d['counts'],len(metrics(c)),d['elapsed_sec'],d['peak_rss_mib'])
    return d,r,c

def independently_check(d,c):
    # Parse the public ceiling table instead of importing scorer constants.
    contract=(task/'environment/CONTRACT.md').read_text().split('|---|---:|---:|')[1]
    limits=[tuple(map(float,row.split('|')[2:4])) for row in contract.splitlines() if row.startswith('|')]
    assert len(limits)==6
    values=metrics(c)
    if not values:
        return
    assert len(values)==12
    for (key,m,l,mp,w,h,wp),limit in zip(table(d),limits,strict=True):
        assert (l,h)==limit
        col=[row[key] for row in values.values()]
        assert math.isclose(statistics.fmean(col),m,rel_tol=1e-14)
        assert max(col)==w
    for x in c:
        vals=x['details']['metrics']
        count=sum(v>lim[1] for v,lim in zip(vals.values(),limits,strict=True))
        assert len(x['details']['individual_failures'])==count
        assert x['pass']==(not count and not x['details']['errors'])

def crosscheck_normalization(name):
    # Raw errors from the absolute-scale pilot on identical shifts. The
    # independent severity script uses flattened masks for the clean spans.
    offsets={'correction':811375193}
    raw=metrics(read(a/'r1/absolute'/(name+'.log'))[2])
    final=metrics(read(logs/(name+'.log'))[2])
    assert len(raw)==len(final)==12
    n=0
    for line in (a/'r1/absolute/severity.log').read_text().splitlines():
        if 'regime_' not in line: continue
        seed,k,change,difficulty=line.split()
        if int(seed)!=offsets.get(name,0):continue
        n+=1
        src,dst=raw[k],final[k]
        for key in ('P_mae','A_mae_scaled','D_rms_clipped','quiet_rms'):
            assert src[key]==dst[key]
        for key,num,floor,scale in [('active_relative','active_diff_mae',.008,change),('gap_relative','lost_rms',.006,difficulty)]:
            assert math.isclose(dst[key],src[num]/math.sqrt(floor**2+float(scale)**2),rel_tol=1e-12)
    assert n==12

def run():
    for line in (logs/'frozen.sha256').read_text().splitlines():
        sha,name=line.split()
        assert hashlib.sha256((task/name).read_bytes()).hexdigest()==sha,name
    for line in (logs/'replay.txt').read_text().splitlines():
        if '.py ' in line:
            name,size,digest=line.split()
            data=(a/'a-controls/r0_winner'/name).read_bytes()
            assert len(data)==int(size) and hashlib.sha256(data).hexdigest()==digest
    old,r,c=checks('replay')
    assert r==1. and len(metrics(c))==12
    harbor=next((a.parents[1]/'synth/harbor-jobs/bme-sol-bme-186-miccai-melon-mul-r0-a1-1798611556').glob('*/verifier/results.json'))
    assert metrics(c)==metrics(json.loads(harbor.read_text())['cases'])
    for name in controls:
        d,r,c=checks(name)
        independently_check(d,c)
        if name!='nop': crosscheck_normalization(name)
        assert r==0 and d['counts']['fail']>0
        if name=='nop':
            assert all('NotImplementedError' in x['details'].get('traceback','') for x in c)
        elif name=='standalone_bypass':
            assert metrics(c)==metrics(read(logs/'dev1.log')[2])
            assert all('preprocess.restore' in str(x['details']['errors']) and not x['details']['individual_failures'] for x in c)
        else:
            assert len(metrics(c))==12 and sum(bool(x['details']['individual_failures']) for x in c)>=4
            assert all(not x['details']['errors'] for x in c)
            if name=='r0_winner':
                assert all(len(x['details']['individual_failures'])==6 for x in c)
    distinct=[]
    for group in ['dev','fresh']:
        before=None
        for i in (1,2):
            d,r,c=checks(group+str(i))
            assert r==1 and d['counts']['pass']==23 and d['elapsed_sec']<540/4
            independently_check(d,c)
            assert len(table(d))==6
            if before is not None: assert metrics(c)==before
            before=metrics(c)
            for row in table(d):
                assert all(15<=m<=24 for m in (row[3],row[6])),(group,row)
        distinct.append(before)
    assert all(distinct[0][k]!=distinct[1][k] for k in distinct[0])
    assert checks('correction')[1]==1.
    crosscheck_normalization('dev1')
    crosscheck_normalization('correction')
    print("PASS")
if __name__=='__main__':run()
