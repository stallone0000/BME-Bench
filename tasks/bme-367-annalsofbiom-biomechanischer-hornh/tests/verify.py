import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

SEED = 693137, 80734291
N = 384
SIZE = N * len(SEED)
LIMIT = np.array([3.43, .86, 5.70, 3.67, .472, .165])
CAP = np.array([4.02, 1.07, 6.78, 4.32, .606, .225])
LO = np.array([7., 42., 7., 48.])
HI = np.array([21., 104., 27., 156.])
KEYS = ['Local','Membrane','Fast','Slow','EHZ','CIT']
# Thickness, age, cylinder, focal stage, swelling, support, force profile,
# depth noise, slip probability, gap width and challenge pressure.
REGIMES = [
 (545,35,.5,0,0,'slide',0,.048,.75,10,29),
 (480,24,1.8,0,0,'fixed',1,.052,.82,12,17),
 (603,77,.9,0,0,'slide',2,.054,.85,14,42),
 (535,33,1.2,1.6,0,'slide',1,.046,.94,19,26),
 (560,45,.6,2.4,0,'fixed',2,.052,.90,10,7),
 (530,32,2.0,3.1,0,'slide',0,.057,.79,14,44),
 (555,65,.7,0,65,'fixed',2,.048,.93,17,14),
 (505,59,1.6,0,110,'slide',1,.05,.88,14,31),
 (575,27,2.3,2,0,'slide',0,.056,.82,17,8),
 (550,71,1.0,0,150,'fixed',0,.052,.89,15,32),
 (498,41,.8,2.7,0,'fixed',1,.05,.93,11,41),
 (590,57,2.5,0,0,'slide',2,.056,.91,19,16),
]

def phantom(rng, k):
    cct,age,cyl,kc,ed,bc,mode,_,_,_,test=REGIMES[k]
    cfg=dict(Eye=dict(kMeanD=42.2+0.55*(k%5),cylD=cyl,cylAxisDeg=(29*k)%180,
                      q=-0.22,cctUm=cct,periphUm=115,epiUm=50,limbusMm=11.7,
                      iopMmHg=15,ageY=age,stiffness=1.),
             Keratoconus=dict(enable=bool(kc),stage=kc,xMm=-.7+.27*(k%6),yMm=-1.05,widthMm=1.22),
             Edema=dict(enable=bool(ed),stromaUm=ed),
             Numerics=dict(rings=9,meridians=20,boundary=bc))
    pressures=[3.5+.4*(k%3),10.+k%4,21.+k%3,35.+k%5,test]
    t=np.arange(1,193)
    force=[]
    for j,peak in enumerate([153,231,334,413]):
        ramp=[24,48,69][(mode+j)%3]
        w=[.55,.74,.42][mode]
        f=w*np.clip(t/ramp,0,1)+(1-w)*np.clip((t-ramp-26)/(20+4*j),0,1)
        force.append((f*peak).tolist())
    theta=rng.uniform(0,2*np.pi,N)
    r=2.45*np.sqrt(rng.random(N))
    rows=[dict(X=x,Y=y) for x,y in zip(r*np.cos(theta),r*np.sin(theta))]
    p=rng.uniform(LO,HI,(N,4))
    return dict(Config=cfg,Pressure=pressures,Force=force,Samples=rows),p

def contaminate(b,p,tension,rng,k):
    _,_,_,_,_,_,_,sigma,prob,gap,_=REGIMES[k]
    f=np.array(b['Force'])
    n=f.shape[1]
    # Discrete contact model in mm, MPa, N. Four unloaded histories.
    a=p[:,0,None]/1000
    m=p[:,1,None]/1000*(tension[:,:4]/.01)**.5273
    dl,dm=np.exp(-1/p[:,2:,None]).transpose(1,0,2)
    u=ql=qm=0.
    y=np.empty((N,4,n))
    for j in range(n):
        ql=dl*ql
        qm=dm*qm
        du=(.75/np.sqrt(.5)*1e-6*f[:,j]-a*(u+2.232*ql)-m*(u+1.193*qm))/(3.232*a+2.193*m)
        u=u+du
        ql=ql+du
        qm=qm+du
        y[:,:,j]=1000*u**(2/3)
    shape=(N,4,1)
    t=np.arange(n)
    y+=rng.uniform(-1.3,1.3,shape)+rng.uniform(-.85,.85,shape)*t/(n-1)
    y+=rng.normal(size=y.shape)*sigma*(1+.18*np.sin(t/19+k))
    sign=rng.choice([-1.,1.],size=shape)
    slip=rng.uniform(.18,.52,shape)*sign*(rng.random(shape)<prob)
    y+=slip*(t>=rng.integers(14,n-13,shape))
    burst=t-rng.integers(2,n-6,shape)
    y+=rng.normal(0,.65,shape)*((burst>=0)&(burst<rng.integers(2,7,shape)))
    y+=rng.normal(0,1.2,y.shape)*(rng.random(y.shape)<.018)
    missing=t-rng.integers(1,n-gap,shape)
    y[((missing>=0)&(missing<gap))|(rng.random(y.shape)<.045)]=-999
    for s,d in zip(b['Samples'],y):
        s['Depth']=d.tolist()

def reference(b,p,exe):
    fields=[dict(X=s['X'],Y=s['Y'],Depth=[v.tolist()]) for s,v in zip(b['Samples'],p)]
    return invoke(exe,dict(b,Samples=fields),False)

def invoke(exe,b,candidate):
    kwargs={}
    if candidate:
        kwargs=dict(user=65534,group=65534,extra_groups=[],env=dict(
            PATH='/usr/local/bin:/usr/bin:/bin',HOME='/tmp',GOMAXPROCS='2',
            OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',TORCH_NUM_THREADS='2'))
    with tempfile.TemporaryFile() as fout:
        subprocess.run([exe],input=json.dumps(b,allow_nan=False).encode(),stdout=fout,
                       timeout=90,check=True,cwd=exe.parent,**kwargs)
        assert fout.tell()<=2000000
        fout.seek(0)
        return json.load(fout)

def values(rows):
    assert type(rows) is list and len(rows)==SIZE
    for e in rows:
        assert type(e) is dict and set(e)==set(KEYS+['T'])
        assert type(e['T']) is list and len(e['T'])==5
        assert all(type(x) in (int,float) and np.isfinite(x) for x in e['T']+[e[k] for k in KEYS])
    return np.array([[e[k] for k in KEYS] for e in rows]),np.array([e['T'] for e in rows])

def build(d):
    stock=Path('/opt/stock')
    digest=hashlib.sha256()
    for f in sorted(stock.rglob('*')):
        if f.suffix in ('.go','.mod'):
            digest.update(str(f.relative_to(stock)).encode()+b'\0'+f.read_bytes())
    assert digest.hexdigest()=='712f699a9653fa96d84246d686e1225f6210527c316d8ca42a824ef78eb1ea40'
    ref=d/'trusted'
    work=d/'submission'
    for folder in (ref,work):
        shutil.copytree(stock,folder)
    ni=Path('sim/ni.go')
    (ref/ni).write_text((ref/ni).read_text().split('func Identify(')[0]+Path('truth.go').read_text())
    src=Path('/workspace/sim')
    assert (src/'ni.go').read_bytes()!=(stock/ni).read_bytes(), 'untouched indentation module'
    for f in src.iterdir():
        if f.name!='types.go' and f.suffix in ('.go','.py') and f.is_file() and not f.is_symlink():
            shutil.copyfile(f,work/'sim'/f.name)
    for folder in (ref,work):
        subprocess.run(['go','build','-o','probe','.'],cwd=folder,check=True,timeout=90)
    ref.chmod(0o700)
    d.chmod(0o711)
    return ref/'probe',work/'probe'

def main():
    errors=[]
    with tempfile.TemporaryDirectory() as td:
        trusted,submission=build(Path(td))
        for k in range(len(REGIMES)):
            groups=[]
            for seed in SEED:
                rng=np.random.default_rng([seed,k])
                sub,params=phantom(rng,k)
                groups.append((sub,params,rng))
            b=dict(sub,Samples=[s for batch,_,_ in groups for s in batch["Samples"]])
            p=np.vstack([v for _,v,_ in groups])
            target,t=values(reference(b,p,trusted))
            for j,(batch,v,rng) in enumerate(groups):
                contaminate(batch,v,t[j*N:(j+1)*N],rng,k)
            y,estimated_t=values(invoke(submission,b,True))
            assert np.all((y[:,:4]>=LO)&(y[:,:4]<=HI))
            assert np.all(estimated_t>0) and np.max(abs(estimated_t-t))<=1e-9
            replay,_=values(reference(b,y[:,:4],trusted))
            assert np.max(abs(y[:,4:]-replay[:,4:]))<=1e-6
            assert np.all((y[:,4:]>0)&(y[:,4:]<[500,100]))
            err=100*np.abs(np.log(replay/target))
            err[:,5]=abs(replay[:,5]-target[:,5])
            errors.append(err.mean(0))
            print(k,np.round(errors[-1],6),flush=True)
    avg=np.mean(errors,0)
    print('mean',avg,'max',np.max(errors,0))
    print('case failures',np.sum(errors>CAP,axis=0))
    assert np.all(avg<=LIMIT) and np.all(errors<=CAP)

if __name__=='__main__':
    main()
