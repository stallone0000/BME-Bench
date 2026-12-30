"""Receipt consistency, scoring and repeatability checks for the repaired gate."""
from pathlib import Path
import json, re, hashlib
root=Path(__file__).resolve().parent
a=root.parent
task=a.parents[1]/'tasks'/a.name
metrics=['voltage','slope','rhythm','local_peak','representation']
names=['36,40,32','40,40,44','32,36,40','40,32,36','pooled','worst_period']
controls=['nop','standalone_bypass','decoupled_or_static','strong_cauchy_irls','strong_competent_baseline']
def receipt(run):
    path=root/run
    d=json.loads((path/'results.json').read_text())
    d.update(reward=float((path/'reward.txt').read_text()),run=run)
    d['byid']={x['id']:x for x in d['cases']}
    log=(path/'gate.log').read_text()
    d['seconds']=int(re.search(r'elapsed_ns (\d+)',log)[1])/1e9
    d['mib']=int(re.search(r'peak_bytes (\d+)',log)[1])/2**20
    return d
def quality(r):
    return [r['byid'][k+'_'+m] for k in names for m in metrics]
def margin(c):return 100*(1-c['value']/c['ceiling'])
def bindings(r):
    return [max((r['byid'][n+'_'+m] for n in names[:4]),key=lambda c:c['value']) for m in metrics]+quality(r)[20:]
def check():
    for line in (root/'locked.sha256').read_text().splitlines():
        h,f=line.split()
        assert hashlib.sha256((task/f).read_bytes()).hexdigest()==h
    for src in (task/'tests').iterdir():
        strip=lambda x:re.sub(r'seed=\d+','seed=_',x.read_text())
        assert strip(src)==strip(root/'heldout'/src.name)
    r=[receipt('oracle-'+s+'-'+str(i)) for s in ['dev','fresh'] for i in (1,2)]
    for d in r:
        assert d['reward']==1 and d['counts']['pass']==45
        assert d['mib']<=3072 and d['seconds']<=120
        print(d['run'],d['seconds'],d['mib'],min(map(margin,quality(d))),max(map(margin,quality(d))))
        assert len(d['summary']['waveform_sha256'])==48
        for line in (task/'environment/CONTRACT.md').read_text().splitlines():
            cells=[x.strip() for x in line.strip('|').split('|')]
            if len(cells)!=6 or cells[0] not in ('Worst recording','Pooled'):
                continue
            for k in (names[:4] if cells[0]=='Worst recording' else ['pooled']):
                for m,limit in zip(metrics,cells[1:]):
                    c=d['byid'][k+'_'+m]
                    assert c['ceiling']==float(limit)/1e6
                    if k=='pooled':
                        mean=sum(d['byid'][n+'_'+m]['value'] for n in names[:4])/4
                    else:
                        mean=sum(x[m] for x in d['summary']['periods_ppm'][k])/3e6
                        assert c['value']*1e6<=d['summary']['worst_recording_ppm'][m]
                    assert abs(mean-c['value'])<1e-15
        assert [c['value']*1e6 for c in bindings(d)[:5]]==[d['summary']['worst_recording_ppm'][m] for m in metrics]
        for m in metrics:
            ratios=[z[m]/(1e6*d['byid'][n+'_'+m]['ceiling']) for n,v in d['summary']['periods_ppm'].items() for z in v]
            c=d['byid']['worst_period_'+m]
            assert len(ratios)==12 and c['ceiling']==1.13 and abs(c['value']-max(ratios))<1e-14
    for x,y in (r[:2],r[2:]):
        assert x['summary']['waveform_sha256']==y['summary']['waveform_sha256']
        assert quality(x)==quality(y)
    assert not set(r[0]['summary']['waveform_sha256']) & set(r[2]['summary']['waveform_sha256'])
    b=receipt('oracle-replay-1')
    assert b['reward']==1 and b['counts']['pass']==40
    z=[receipt(c+'-dev-1') for c in controls]
    for d in z:
        assert d['reward']==0 and d['counts']['total']==45
        if 'nop-' not in d['run']:
            assert all(not c['passed'] and c['value']>c['ceiling'] for c in quality(d))
    return r,b,z
if __name__=='__main__':check()
