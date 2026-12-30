from pathlib import Path
import textwrap,sys
src=Path(sys.argv[1])/'environment'
restore="""
from scipy.signal import savgol_filter as sg
n=len(eeg)
valid=np.isfinite(eeg)
y=np.nan_to_num(eeg)
good=valid.sum(1)>=37
base=valid/sigma**2
d=np.zeros((n,2))
def fit(A,w,y):
    at=(w[:,:,None]*A).transpose(0,2,1)
    return np.linalg.solve(at@A+1.e-6*np.eye(A.shape[-1]),at@y[...,None])[...,0]
def smooth(x,mask,k):
    i=np.arange(n)
    return sg(np.column_stack([np.interp(i,i[mask],v[mask]) for v in x.T]),k,3,axis=0)
w=base
for it in range(4):
    A=lead+np.einsum('ij,jkl->ikl',d,gradient)
    M=np.concatenate((A,np.broadcast_to(nuisance,(n,59,8))),axis=2)
    for q in range(4):
        u=fit(M,w,y)
        e=y-(M@u[...,None])[...,0]
        w=base/np.maximum(1,abs(e)/(1.9*sigma))
    z=u[:,:12]
    if it==3: break
    J=np.stack([z@v.T for v in gradient],axis=2)
    dd=fit(np.concatenate((M,J),axis=2),w,e)[:,-2:]
    v=d+dd
    d=smooth(np.clip(v,-5,5),good & (abs(v).max(1)<6),49)
    d=np.clip(d,-5,5)
out=[]
for block in np.split(z,2,axis=1):
    c=block[:,::2]+1j*block[:,1::2]
    h=np.arange(1,4)
    p=np.angle(c[:,0])
    for _ in range(3):
        b=c*np.exp(-1j*p[:,None]*h)
        p+=(np.angle(b)@h)/14
    a=b.real.mean(1)
    ok=good & (a>.4) & (a<1.5) & (np.max(abs(b-a[:,None]),axis=1)<.39)
    ph=np.zeros(n)
    ph[ok]=np.unwrap(p[ok])
    ph,a=smooth(np.column_stack((ph,a)),ok,37).T
    b=a[:,None]*np.exp(1j*ph[:,None]*h)
    out.append(np.stack((b.real,b.imag),axis=2).reshape(n,6))
return np.clip(np.hstack(out),-1.6,1.6),d
"""
decode="""
x=tokens.copy()
for _ in range(8):
    x+=.8*(tokens-graph.encode(x@lead.T))
out=[]
for b,coef in zip(np.split(x,2,axis=1),atlas):
    c=b[:,::2]+1j*b[:,1::2]
    h=np.arange(1,4)
    p=np.angle(c[:,0])
    for _ in range(3):
        p+=np.angle(c*np.exp(-1j*p[:,None]*h))@h/14
    a=abs(c).mean(1)
    u=a[:,None]*np.exp(1j*p[:,None]*np.arange(1,5))
    out.append(coef[0]+u.real@coef[1::2]+u.imag@coef[2::2])
return np.hstack(out)
"""
for name in ['strong-competent-baseline','static','standalone-bypass']:
    wd=Path(name)
    wd.mkdir(exist_ok=True)
    for file,body in [('graph.py',restore),('trajectory.py',decode)]:
        s=(src/file).read_text()
        if name=='static':
            body=body.replace('if it==3','if it==0')
        if name=='standalone-bypass':
            body=body.replace('range(8)','range(0)')
        (wd/file).write_text(s.split('        # BEGIN EDIT')[0]+'        # BEGIN EDIT\n'+textwrap.indent(body.strip(),' '*8)+'\n        # END EDIT\n')
