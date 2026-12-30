import sys, copy, os, tempfile, json
sys.path[:0]=['/tests','/private']
import grade as g, static, numpy as np
static.fastest=g.motion.fastest
for i in range(12):
    c=g.generate(i)
    s=len(c['windows'])
    assert c['wet'].shape==(3,8,len(c['spots']),c['wet'].shape[-1])
    assert c['wet'].shape[-1]<=192 and len(c['spots'])<=216
    assert 0<=c['obstruction'].min()<=c['obstruction'].max()<=1
    for j,group in enumerate(c['windows']):
        assert 1<=len(group)<=40
        assert all(7<=len(r)<=11 and (np.diff(r)<0).all() and a+len(r)<=len(c['spots']) for a,r in group)
        if j:
            prev=c['windows'][j-1]
            assert max(a+len(r) for a,r in prev)<=min(a for a,r in group)
            assert min(r[0] for _,r in group)-max(r[-1] for _,r in prev)>=9
    p=static.plan(c)
    assert 'ratios' in g.replay(c,p)
print('12 catalogue and mechanical replays passed')
def reject(p):
    try: g.replay(c,p)
    except (ValueError,TypeError) as e: print('rejected',e)
    else: raise AssertionError
for k,v in [('speed',True),('speed',np.int64(0)),('speed',1),('trim',5),('trim',2),('choice',-1),('choice',40)]:
    u=copy.deepcopy(p)
    u[k][0]=v
    reject(u)
for u in [dict(p,extra=[]),dict(p,trim=p['trim'][:-1]),dict(p,speed=[0]*len(p['speed']))]:
    reject(u)
for k in [-1,16,15]:
    u=copy.deepcopy(p)
    u['speed'][1]=k
    reject(u)
c['wet'].fill(1000)
c['obstruction'].fill(0)
a,r=c['windows'][0][p['choice'][0]]
for d,q,expected,b in [(0,0,0,0),(-6,0,0,0),(-3,.5,.5,.25),(-3,1,0,1)]:
    c['wet'][:,:,a,:]=int(r[0])+d
    c['obstruction'][:,a,:]=q
    res=g.replay(c,p)
    assert res['minimum']==expected and res['losses'][2]==b
print('strict hit edges, partial and fully obstructed hits passed')
with tempfile.TemporaryDirectory() as tmp:
    os.chdir(tmp)
    g.run=lambda i,*args:i
    g.generate=lambda i:i
    for x,y,reward in [(.9,.9,1),(.95,.95,0),(1.001,.8,0)]:
        g.replay=lambda i,p:dict(errors=['cold'] if i==0 and x>1 else [],ratios=[x if i==0 else y]*4)
        g.main()
        assert float(open('reward.txt').read())==reward
print('3 aggregation probes passed')
