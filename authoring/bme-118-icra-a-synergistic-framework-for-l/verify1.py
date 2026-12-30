from margins1 import *
import hashlib
from collections import Counter
def digest(cases):
    return hashlib.sha256(json.dumps(cases,sort_keys=True).encode()).hexdigest()

def checks(name):
    cases,t,r=read(name)
    if name.startswith(('standalone_bypass','nop')):
        assert len(cases)==1 and 'unchanged cosserat.py' in str(cases[0]) and r==0
        return cases,t,r
    assert len(cases)==13 and sum(x['ticks'] for x in cases[:-1])==999
    summary(cases)
    for case in cases:
        fail=set()
        pooled=case['family']=='pooled'
        for k,v,l in zip(axes,case['rms'].values(),limits[:6] if pooled else limits[6:12]):
            if v>l:fail.add(k)
        if not pooled:
            if case['min_gap']<limits[12]:fail.add('gap')
            if case['max_tip']>limits[13]:fail.add('peak')
            if max(case['dose'])>limits[14]:fail.add('dose')
            for k,v in case['max_fractions'].items():
                # Maxima are normalized, so check the boundary uncertainty interval separately.
                if v>1+1e-7/.72:fail.add(k)
                elif v>1+1e-7/9.4: raise ValueError('actuator ratio requires componentwise recheck')
        assert fail==set(case['failures']) and case['pass']==(not fail),(name,case,fail)
    assert r==float(all(c['pass'] for c in cases))
    return cases,t,r

def results(names):
    ores=[]
    for name in names:
        cases,t,r=checks(name)
        families={c['family'] for c in cases[:-1] if not c['pass']}
        counts=Counter(k for c in cases[:-1] for k in c['failures'])
        print(name,t,r,len(families),sum(not c['pass'] for c in cases[:-1]),counts)
        if name.startswith(('dev','fresh')):
            assert r==1 and t<=140
            m=margins(summary(cases))
            print('margins',min(m),max(m),digest(cases))
            assert all(.15<=x<=.24 for x in m)
            ores.append(cases)
        else:
            assert r==0
            if name.startswith(('winner','strong')): assert len(families)>=4
    if ores:
        assert len(ores)==4 and ores[0]==ores[1] and ores[2]==ores[3] and ores[0]!=ores[2]
        changed=[i for i in range(12) if ores[0][i]!=ores[2][i]]
        assert changed==[0,3,5,7,8,9,10,11]
        assert len({ores[0][i]['family'] for i in changed})==6
        print('Held-out runs',changed)
if __name__=='__main__': results(sys.argv[1:])
