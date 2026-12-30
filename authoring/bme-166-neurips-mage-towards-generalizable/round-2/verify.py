"""Verify all authoring evidence with Python's standard library."""
import re, math, subprocess, hashlib, json
from margins import get,contract,table,margins,v,task
a=v.parent
names=['r1_winner','strong_competent_baseline','decoupled_or_static','two_epoch_history','standalone_bypass','nop']
def reward(name):
    return float((v/name/'reward.txt').read_text())
def wall(name):
    return int(re.search(r'elapsed_ns (\d+)',(v/name/'gate.log').read_text())[1])/1e9
def check_tables(s):
    assert len(s['per_recording_ppm'])==len(s['per_period_ppm'])==4
    for m in s['pooled_ppm']:
        vals=[]
        rec=[]
        for key,d in s['per_period_ppm'].items():
            assert len(d)==3
            means=[r[m] for r in d.values()]
            r=s['per_recording_ppm'][key][m]
            assert math.isclose(sum(means)/3,r,rel_tol=1e-12)
            vals+=means
            rec.append(r)
        assert max(vals)==s['worst_period_ppm'][m] and max(rec)==s['worst_recording_ppm'][m]
        assert math.isclose(sum(rec)/4,s['pooled_ppm'][m],rel_tol=1e-12)
def verify():
    subprocess.run(['sha256sum','-c',str(v/'locked.sha256')],cwd=task,check=True)
    assert len(list(p for p in task.rglob('*') if p.is_file()))==15
    assert (v/'pilot.py').read_bytes()==(task/'solution/inverse.py').read_bytes()
    assert (v/'truncated.py').read_bytes()==(a/'a-controls/two_epoch_history.py').read_bytes()
    assert [line.split()[3] for line in (v/'history_probe.log').read_text().splitlines()]==['True']*3+['False']*2
    assert (v/'weights.log').read_text().strip()=='449 663006 bit-exact'
    assert (v/'physical.log').read_text().count('score check OK')==8
    seeds=(v/'seeds.txt').read_text().split()
    old=['73195001','73195011','73195029','73195047','73195073']
    assert len(set(old+seeds))==10
    for f in (task/'tests').iterdir():
        contents=f.read_text()
        if f.name=='run_verifier.py':
            for x,y in zip(old,seeds):
                contents=contents.replace(x,y)
        assert (v/'heldout'/f.name).read_text()==contents
    print('Seed substitution verified',seeds)
    archived='r1_winner-archived-1'
    assert reward(archived)==1
    prior=json.loads((v/'harbor-r1.json').read_text())['summary']
    for k,x in prior.items():
        if isinstance(x,dict):
            assert x==get(archived)['summary'][k]
    for filename in ('backbone.py','eeg_receiver.py'):
        digest=hashlib.sha256((a/'a-controls/r1_winner'/filename).read_bytes()).hexdigest()
        assert all(digest+'  '+filename in (v/z/'gate.log').read_text() for z in (archived,'r1_winner-dev-1'))
    print('Winning replay matched all archived quality values and both installed files')
    for suite in ('dev','fresh'):
        for i in (1,2):
            n=f'oracle-{suite}-{i}'
            d=get(n)
            s=d['summary']
            assert reward(n)==1 and d['counts']==dict(total=46, **{'pass':46,'fail':0})
            assert 'Receiver interface OK' in (v/n/'gate.log').read_text()
            check_tables(s)
            if i==1:
                ref=s
            assert s['commits_sha256']==ref['commits_sha256'] and table(s)==table(ref)
            hr=sum(margins(s),[])
            assert len(hr)==30 and min(hr)>=15 and max(hr)<=24
            print(n,s['commits_sha256'],min(hr),max(hr),wall(n),s['total_elapsed_sec'])
            assert s['total_elapsed_sec']<=140 and wall(n)<=150 and s['max_call_sec']<=45 and s['peak_rss_mib']<=3072
    assert get('oracle-dev-1')['summary']['commits_sha256']!=get('oracle-fresh-1')['summary']['commits_sha256']
    for mode in names:
        n=mode+'-dev-1'
        d=get(n)
        s=d['summary']
        assert reward(n)==0
        if mode=='nop':
            assert 'NotImplementedError' in str(d['cases'])
            print(mode,'starter')
            continue
        if mode!='r1_winner':
            digest=hashlib.sha256((a/'a-controls'/(mode+'.py')).read_bytes()).hexdigest()
            assert digest+'  decoder.py' in (v/n/'gate.log').read_text()
        print(mode,d['counts'],s['total_elapsed_sec'])
        check_tables(s)
        assert d['counts']=={'total':46,'pass':16,'fail':30}
        assert all(all(x<0 for x in row) for row in margins(s))
        assert all(c['status']=='pass' or c['name'].startswith(('recording_mean_','pooled_','global_worst_period_ppm_')) for c in d['cases'])
    print('All gates passed')
if __name__=='__main__':
    verify()
