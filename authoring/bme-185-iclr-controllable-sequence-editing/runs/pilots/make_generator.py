from pathlib import Path
a=Path(__file__).parent
tests=a.parents[1]/'tasks'/a.name/'tests'
p=a/'round1/runs/pilots/pilot3b.py'
s=p.read_text()
ref=(a.parents[1]/'easy-pool'/(a.name+'__round-1')/'tests/hidden_cohorts.py').read_text()
s=s[:s.index('REGIMES')] + 'from pathlib import Path\nimport torch.nn as nn\n'+ref[ref.index('PANEL_SHA'):ref.index('BRIDGE_STATES')]+ref[ref.index('class _Ref'):ref.index('def ref_fluid_forward')]+'''
REGIMES=('washout','reverse_pulse','sparse_baseline','clustered_visits',
         'late_crossover','high_exchange')
N,H,M,K,E=144,4,20,48,3

def assay(b,y,route,diagnostic=False):
    n,m=b['channel'].shape
    h=np.ones((n,8))
    wall=np.full((n,8),.225)
    i=np.arange(n)
    outlet=np.empty((n,m))
    error=0.
    for j in range(m):
        c=b['channel'][:,j]
        key=i,c
        a=b['retain'][:,j]
        sample=(b['mix'][:,j]*y[i,:,c]).sum(axis=1)
        source=i^route[:,j//5].repeat(2)
        pool=a*h[key]+(1-a)*sample[source]
        old=wall[key]
        capture=b['uptake'][:,j]*(1-old/.45)*pool/(1+pool)
        release=b['elute'][:,j]*old
        wall[key]=old+capture-release
        h[key]=pool+release-capture
        x=b['exchange'][:,j]
        outlet[:,j]=(1-x)*h[key]+x*h[i^1,c]
        diff=wall[key]+outlet[:,j]-old-pool
        error=max(error,abs(diff.reshape(-1,2).sum(1)).max())
        assert np.all((0<=wall[key])&(wall[key]<=.45)) and np.all(h[key]>0)
    assert error<1.e-12
    return error if diagnostic else np.log(outlet)

''' +s[s.index('def study'):]
s=s.replace('reference_simulate','ref_simulate').replace('    S=np.empty','    route=np.empty((pairs,0),dtype=int)\n    S=np.empty')
s=s.replace('if r==8','if r==3').replace('if r in [3,9]:','if r==3:').replace('        if r==9:\n            mask[:,[0,-1]]=e==0\n','').replace('if r==6 else 2','if r==1 else 2').replace('j%6','j%5')
s=s.replace('(r==0 and e==1) or (r==6 and e==2)','r==0 and e==1').replace('        if r==7: sigma=rng.uniform(.004,.010,(n,m))','''        if r==4: sigma=rng.uniform(.004,.010,(n,m))
        route=np.concatenate([route,rng.integers(2,size=(pairs,h))],axis=1)
        load=(r+e)%2==0
        uptake=rng.uniform(.23,.39,(n,m)) if load else rng.uniform(.07,.22,(n,m))
        elute=rng.uniform(.10,.28,(n,m)) if load else rng.uniform(.34,.64,(n,m))''')
s=s.replace('+=.028*ref','+=.043*ref').replace('sigma=sigma,bias=', 'uptake=uptake,elute=elute,sigma=sigma,bias=')
s=s.replace('l=assay(b,y)','l=assay(b,y,route)').replace('yield b,(u,y,alt,offset)','yield b,(u,y,alt,S.repeat(2,0),route)')
(tests/'hidden_cohorts.py').write_text(s)
