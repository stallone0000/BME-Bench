#!/bin/bash
set -eu
cd /workspace
sed -i '/^# Extension point/,$d' trajectory.py
cat >> trajectory.py <<'PY'
# Extension point
def plan(case):
    w=case['windows']
    choice=[min(range(len(s)),key=lambda j:(abs(len(s[j][1])-9),abs(j-len(s)/2))) for s in w]
    a=[]
    sw=[]
    for slot,j in zip(w,choice):
        start,r=slot[j]
        if a:
            sw.append(case['up'])
        a.extend(range(start,start+len(r)))
        sw.extend([case['down']]*(len(r)-1))
    irr=(.005*case['mu'][a]+.002*(case['spots'][a]-1)).tolist()
    gaps=[(v-u)*case['pitch'] for u,v in zip(a,a[1:])]
    n=case['levels']
    m=case['machine']
    _,v=fastest(irr,sw,gaps,case['window'],m,n)
    return dict(choice=choice,trim=[0]*len(a),speed=[round(x*(n-1)/m['v_max']) for x in v])
PY
