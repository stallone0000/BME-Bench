"""Check exact workload identities, structural discrimination, time and score margins."""
from pathlib import Path
import json,hashlib,re
d=Path(__file__).resolve().parent
a=d.parent
t=a.parents[1]/'tasks'/a.name
seed=(d/'fresh.seed').read_text().strip()
scores='Expression Phase Activity Capture State'.split()
plates='return_lag direction_changes depletion_front delayed_panel optical_continuity crossed_banks'.split()
runs='dev1 fresh1 dev2 fresh2'.split()
mandatory='r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop'.split()
controls=mandatory+['independent_routing','no_continuity']

def manifest():
    entries={}
    for line in (d/'frozen.sha256').read_text().splitlines():
        digest,key=line.split()
        entries[key]=digest
    assert {str(p.relative_to(t)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in t.rglob('*') if p.is_file()}==entries
    for line in (d/'controls.sha256').read_text().splitlines():
        digest,key=line.split()
        assert hashlib.sha256((a/key).read_bytes()).hexdigest()==digest
    assert seed!='71952491'
    for p in (t/'tests').iterdir():
        expected=p.read_bytes().replace(b'SEED = 71952491',b'SEED = '+seed.encode())
        assert expected==(d/'fresh'/p.name).read_bytes()
    for filename in ['network.py','diffusion.py','frozen.npz','engine.py']:
        assert (t/'environment'/filename).read_bytes()==(t.parents[1]/'easy-pool'/(a.name+'__round-1')/'environment'/filename).read_bytes()
    listed=set()
    for text in (a/'PUBLIC-HANDOFF.md').read_text().splitlines():
        if re.match('^[a-f0-9]{64} ',text):
            digest,key=text.split()
            assert entries[key]==digest
            listed.add(key)
    assert listed=={k for k in entries if k.startswith('environment/') or k in ('task.toml','instruction.md')}

def read(key):
    s=(d/'logs'/(key+'.log')).read_text()
    wall,peak,reward=re.search(r'wall (\d+) peak (\d+) reward ([01]\.0)',s).groups()
    data=json.loads(s[s.index('{'):])
    assert data['reward']==float(reward)
    data.update(wall=int(wall),peak=int(peak)/2**20)
    f=data['families']
    data['bad']=[k for k in plates if k in f and not f[k]['passed']]
    data['score_bad']=[k for k in plates if k in f and f[k]['ratios'] and max(f[k]['ratios'].values())>1.24]
    assert f['integrity']['passed']
    if key in runs:
        assert data['reward']==1. and data['counts']['pass']==53 and s.startswith('interface OK')
        assert data['wall']*4<=600 and data['summary']['worker_wall_sec']*4<=400
        assert data['summary']['peak_rss_mib']<=2048
        margins=[]
        for lock in plates+['pooled_sla']:
            for name in scores:
                ratio=f[lock]['ratios'][name]
                margin=1-ratio/(1.20 if lock=='pooled_sla' else 1.24)
                assert .15<=margin<=.24
                margins.append(margin*100)
        data['margins']=margins
    if key in controls:
        assert data['reward']==0.
        if key=='nop':
            assert 'NotImplementedError' in data['cases'][-1]['detail']
        else:
            assert data['counts']['total']==53
        if key in mandatory[:2]+controls[5:]:
            assert f['runtime']['passed'] and f['boundary_edge']['passed']
            assert f['pooled_sla']['ratios'] and all(f[k]['ratios'] for k in plates)
        if key in controls[5:]:
            assert f['optical_continuity']['ratios']['Capture']>1.24
        if key=='r1_winner':
            assert len(data['score_bad'])==6
            assert min(f['pooled_sla']['ratios'].values())>1.20
            assert sum(c['detail'].startswith('shared balance error') for c in data['cases'])==6
        if key in mandatory[:2]:
            assert len(data['score_bad'])>=4
        if key=='strong_competent_baseline':
            assert all(c['passed'] for c in data['cases'] if c['id'].startswith('hard_'))
    return data

def check():
    manifest()
    results={}
    for k in runs+controls:
        x=results[k]=read(k)
        print(k,x['reward'],x['counts']['pass'],x['wall'],x['score_bad'])
    for r in ('dev','fresh'):
        x,y=[results[r+str(i)] for i in (1,2)]
        assert x['summary']['output_sha256']==y['summary']['output_sha256']
        assert x['families']==y['families']
    assert results['dev1']['summary']['output_sha256']!=results['fresh1']['summary']['output_sha256']
    return results

if __name__=='__main__':
    check()
