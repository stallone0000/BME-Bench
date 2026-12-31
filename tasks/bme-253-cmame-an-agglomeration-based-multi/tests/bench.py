import os, sys, time, tempfile, subprocess, shutil, resource
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.linalg import cho_factor,cho_solve
from scipy.ndimage import gaussian_filter
import sheet
from threadpoolctl import threadpool_limits
_blas = threadpool_limits(limits=1, user_api="blas")

# Numbers are grouped by sheet, optics, corruption, contacts and initial state.
CASES=[
 (.34,.11,.20,.67,.008,.17,.025,.018,4,1.,1.5,.10,.19),
 (.13,.61,.18,.74,.008,.12,.02,.016,5,.96,1.6,.11,.20),
 (.46,.39,.24,.87,.006,.10,.03,.019,4,1.04,1.4,.09,.21),
 (.21,.08,.15,.59,.010,.23,.04,.012,5,.94,1.6,.14,.18),
 (.7,.14,.23,.68,.007,.19,.025,.023,4,1.03,1.7,.08,.22),
 (.12,.16,.16,.64,.009,.29,.02,.025,4,.94,1.5,.09,.17),
 (.43,.37,.25,.61,.008,.14,.065,.017,5,.96,1.8,.11,.20),
 (.16,.55,.23,.76,.008,.21,.03,.018,5,1.08,1.5,.15,.19)]
N=16
B=192
STEPS=7
POOL=[.0194,.00215,.00338,.00174,.00342,.0349]
WORST=[.0214,.00254,.00386,.00199,.00450,.0400]

def phantom(seed,case):
    r=np.random.default_rng(seed)
    rx,ry,ms,blur,noise,drop,spike,drift,k,size,stretch,sat,pre=case
    n=N
    dt=ms*.001
    y,x=np.indices((n,n)).reshape(2,-1)
    design=np.stack([np.ones_like(x),(x-7.5)/8,(y-7.5)/8],axis=-1)
    impulses=[]
    faults=[]
    for _ in range(B//4):
        spots=[]
        field=np.zeros((n*n,4))
        fault=r.integers(4)
        weak=r.integers(k)
        faults.append(fault)
        while len(spots)<k:
            cx,cy=r.uniform(.3,n-1.3,2)
            if any((cx-i)**2+(cy-j)**2<13 for i,j in spots):
                continue
            spots.append((cx,cy))
            phi=r.uniform(0,2*np.pi)
            s,c=np.sin(phi),np.cos(phi)
            a=size*r.uniform(.66,.98)
            b=a*r.uniform(1,stretch)
            v=(x-cx)*c+(y-cy)*s
            z=(y-cy)*c-(x-cx)*s
            strength=r.uniform(.34,.67)*np.clip(1+r.normal(0,.023,4),.94,1.06)
            if len(spots)==weak+1:
                strength[fault]*=r.uniform(.22,.67)
            main=np.exp(-.5*((v/b)**2+(z/a)**2))
            halo=np.exp(-.5*(((v-1.25*b)/(1.1*b))**2+((z-.65*a)/a)**2))
            field+=((1-sat)*main+sat*halo)[:,None]*strength
        impulses.append(np.minimum(.8,field))
    truth=np.hstack(impulses)
    def background():
        surf=gaussian_filter(r.normal(size=(n,n,B)),(1.10,1.10,0)).reshape(n*n,B)
        surf=(surf-surf.min(0))/np.ptp(surf,axis=0)
        return np.repeat(surf,4,axis=0)
    u=background()*pre
    w=.06+2.8*u+background()*.08
    mass,A=sheet.operators(n,rx,ry)
    lu=splu(A.tocsc())
    clean=roll(u,w,dt,truth,mass,lambda b,x:lu.solve(b))
    assert clean.min()>=-.2 and clean.max()<=1.25
    data=np.empty_like(clean[:3])
    for j in range(B):
        sx,sy=r.uniform(-.63,.63,2)
        coeff=r.uniform(-1,1,3)*[.22,.16,.16]
        gain=np.exp(design@coeff)
        def kernel(grid,shift):
            h=np.exp(-.5*((grid[None,:]-grid[:,None]-shift)/blur)**2)
            return h/h.sum(axis=1,keepdims=True)
        h=kernel(x,sx)*kernel(y,sy)*n*n
        data[:,:,j]=(clean[:3,:,j]@h.T)*gain
    data+=r.normal(0,noise,data.shape)
    data+=design@r.normal(0,drift,(3,3,B))
    data+=r.normal(0,.13,data.shape)*(r.random(data.shape)<spike)
    data[r.random(data.shape)<drop]=np.nan
    for j in range(B):
        i,l=r.integers(0,n-2,2)
        data[:,(x>=i)&(x<i+3)&(y>=l)&(y<l+3),j]=np.nan
    inp=dict(n=n,dt=dt,rx=rx,ry=ry,blur=blur,noise=noise,sites=k,u=u,w=w,frames=data)
    return inp,truth,clean,mass,A,np.array(faults)

def roll(u,w,dt,q,mass,solve):
    series=[]
    for step in range(STEPS):
        w,current=sheet.reaction(u,w,dt)
        load=u-100*dt*current
        if step==0:
            load+=np.repeat(q,4,axis=0)
        rhs=mass@load
        u=solve(rhs,u)
        if np.max(abs((mass@u-rhs).sum(axis=0)))>1.e-5:
            raise ValueError('insulated sheet balance')
        series.append(u.reshape(N*N,4,-1).mean(1))
    return np.stack(series)


def injection(blocks):
    ids=sheet.groups(N)
    # Require exact reproduction of four independent scalar fields.
    y,x=np.indices((N,N)).reshape(2,-1)
    x=x[:,None]+np.array([0,1,0,1])
    y=y[:,None]+np.array([0,0,1,1])
    def basis(x,y):
        return np.stack([np.ones_like(x),x,y,x*y],axis=-1)
    blocks=blocks.reshape(N*N,4,4)
    for i in np.unique(ids):
        g=ids==i
        a,b=x[g],y[g]
        corners=basis(np.array([a.min(),a.max()]*2),np.repeat([b.min(),b.max()],2))
        if not np.allclose(blocks[g]@corners,basis(a,b),atol=1e-10,rtol=0):
            raise ValueError('transfer reproduction')
    return sp.bsr_matrix((blocks,ids,np.arange(len(ids)+1)),shape=(4*N*N,4*(ids.max()+1))).tocsr()


class Replay:
    def __init__(self,A,P):
        self.A=A
        self.P=P
        self.coarse=cho_factor((P.T@A@P).toarray())
        self.inv=1/A.diagonal()[:,None]
        hi=np.max(np.asarray(abs(A).sum(1))*self.inv)
        self.factors=1/(hi*(.55+.45*np.cos(np.pi*np.array([1,3,5])/6)))
        self.peak=0

    def cycle(self,b):
        p=self.P
        x=self.factors[0]*self.inv*b
        for t in self.factors[1:]:
            x+=t*self.inv*(b-self.A@x)
        x+=p@cho_solve(self.coarse,p.T@(b-self.A@x))
        for t in self.factors[::-1]:
            x+=t*self.inv*(b-self.A@x)
        return x

    def __call__(self,b,u):
        x=u.copy()
        r=b-self.A@x
        target=1e-16*np.sum(b*b)
        rho=0.
        for k in range(31):
            if np.sum(r*r)<=target:
                self.peak=max(k,self.peak)
                return x
            z=self.cycle(r)
            new=np.sum(r*z)
            d=z if k==0 else z+(new/rho)*d
            rho=new
            v=self.A@d
            alpha=rho/np.sum(v*d)
            x+=alpha*d
            r-=alpha*v
        raise ValueError('PCG convergence')


def score(q,truth,states,clean,faults):
    e=q-truth
    def rms(v,mask=None):
        if mask is None:
            return np.sqrt(np.mean(v*v,axis=0)).mean()
        return np.sqrt(np.sum(mask*v*v,axis=0)/np.maximum(1,mask.sum(0))).mean()
    group=e.T.reshape(-1,4,N*N)
    bad=group[np.arange(len(faults)),faults]
    good=group[np.arange(4)!=faults[:,None]].reshape(-1,3,N*N)
    center=good.mean(1)
    return [rms(e,truth>=.22),rms(e,truth<.035),rms((bad-center).T),
            rms((good-center[:,None]).reshape(-1,N*N).T),rms(states[-1]-clean[-1]),
            np.mean(abs(e.reshape(4,4,4,4,B).sum((1,3))).sum((0,1))/truth.sum(0))]

def main(seed):
    start=time.monotonic()
    print('seed',seed,flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        root.chmod(0o755)
        for name in ['estimate.py','poly_utils.h']:
            dest=root/name
            shutil.copyfile('/workspace/'+name,dest)
            dest.chmod(0o644)
        for name in ['sheet.py','transfer.cc','batch.py']:
            shutil.copyfile('/opt/fixed/'+name,root/name)
        def execute(*cmd):
            subprocess.run(cmd,cwd=root,user=65534,group=65534,extra_groups=[],check=True,
                           env={'PATH':os.environ['PATH'],'OPENBLAS_NUM_THREADS':'2','OMP_NUM_THREADS':'2',
                                'MKL_NUM_THREADS':'2','TORCH_NUM_THREADS':'2','HOME':'/tmp'})
        out=root/'out'
        out.mkdir()
        os.chown(out,65534,65534)
        execute('g++','-std=c++17','-O2','transfer.cc','-o','out/transfer')
        execute('python3','-B','batch.py','transfer',str(N))
        if (out/"blocks").stat().st_size!=N*N*16*8: raise ValueError("transfer length")
        P=injection(np.fromfile(out/'blocks',dtype='<f8',count=N*N*16))
        suites=[]
        for i,case in enumerate(CASES):
            inputs,*private=phantom([seed,i],case)
            np.savez(root/f'{i}.npz',**inputs)
            suites.append((inputs,*private))
        execute('python3','-B','batch.py','recover',str(len(CASES)))
        metrics=[]
        for i,(inp,q,ref,m,a,faults) in enumerate(suites):
            path=out/f'{i}.bin'
            if path.stat().st_size!=q.size*8: raise ValueError('length')
            est=np.fromfile(path,dtype='<f8',count=q.size).reshape(q.shape)
            if not (np.isfinite(est).all() and est.min()>=0 and est.max()<=.8):
                raise ValueError('dose bounds')
            solve=Replay(a,P)
            states=roll(inp['u'],inp['w'],inp['dt'],est,m,solve)
            if not np.all(np.isfinite(states)) or states.min()<-.2 or states.max()>1.25:
                raise ValueError('voltage bounds')
            v=score(est,q,states,ref,faults)
            print(i,*('%.9f'%z for z in v),'iters',solve.peak,flush=True)
            metrics.append(v)
        avg=np.mean(metrics,axis=0)
        worst=np.max(metrics,axis=0)
        import json
        report=dict(seed=seed,metrics=['Core','Spill','Loss','Intact','Late','Charge'],regimes=metrics,pooled=avg.tolist(),worst=worst.tolist(),limits=[POOL,WORST],seconds=time.monotonic()-start)
        import hashlib
        report["output_sha256"]=hashlib.sha256(b"".join((out/f"{i}.bin").read_bytes() for i in range(len(CASES)))).hexdigest()
        report["reward"]=float(np.all(avg<=POOL) and np.all(worst<=WORST))
        Path("/logs/verifier/results.json").write_text(json.dumps(report,indent=2))
        print(json.dumps(report),flush=True)
        print('mean',avg,'max',worst,'seconds',time.monotonic()-start,
              'rss KiB',*[resource.getrusage(j).ru_maxrss for j in [0,-1]])
        return bool(np.all(avg<=POOL) and np.all(worst<=WORST))

if __name__=='__main__':
    sys.exit(0 if main(int(sys.argv[1])) else 1)
