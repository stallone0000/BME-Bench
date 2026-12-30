from pathlib import Path
import json,re
r=Path(__file__).resolve().parent
control_names='r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop'.split()
runs=['dev1','dev2','fresh1','fresh2']
def load(name):
    return json.loads((r/(name+'.json')).read_text())
def locks(name):
    return [x for x in load(name)['cases'] if 'value' in x]
def physical(name):
    return [x for x in load(name)['cases'] if 'max_peak' in x]
def timing(name):
    s=(r/(name+'.log')).read_text()
    minutes,seconds=re.search(r'real\s+(\d+)m([0-9.]+)s',s).groups()
    return int(minutes)*60+float(seconds),int(s.splitlines()[-1])/2**20
def verify():
    for name in control_names+runs:
        d=load(name)
        print(name,d['reward'],d['counts'],timing(name))
        assert d['families']['static_integrity']['passed']
        assert d['reward']==float(name in runs)
        assert float((r/(name+'.log')).read_text().splitlines()[-2])==d['reward']
    for name in ['r0_winner','decoupled_or_static','standalone_bypass']:
        p,=physical(name)
        assert p['completed']==len(p['failures'])==3
        print(name,p['sample_mean'],p['max_peak'])
        assert all(any(('K max_err' if name=='standalone_bypass' else 'peak guard') in s for s in e) for _,e in p['failures'])
    assert 'NotImplementedError' in (r/'nop.log').read_text()
    failed=set(x['family'] for x in locks(control_names[1]) if not x['passed'] and x['family']!='pooled')
    print('strong losses',failed)
    assert len(failed)>=4 and len(locks(control_names[1]))==42
    for name in runs:
        assert len(locks(name))==42 and all(p['completed']==72 and not p['failures'] for p in physical(name))
        assert timing(name)[0] <=135
        assert load(name)['families']['reset']['pass']==2
        h=[x['headroom_pct'] for x in locks(name)]
        print(name,min(h),max(h),[(x['family'],x['name'],x['headroom_pct']) for x in locks(name) if not 15<=x['headroom_pct']<=24])
    for a,b in [('dev1','dev2'),('fresh1','fresh2')]:
        assert load(a)['cases']==load(b)['cases']
    assert locks('dev1')!=locks('fresh1')
if __name__=='__main__':
    verify()
