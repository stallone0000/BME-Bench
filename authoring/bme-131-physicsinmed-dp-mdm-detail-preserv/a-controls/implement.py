from pathlib import Path
import sys
mode=sys.argv[1]
receiver = '''
from scipy.optimize import least_squares
class Receiver:
    def __init__(self,scan,basis):
        self.data=scan
        self.B=basis
        self.p=np.zeros((len(scan['nav']),3))
        h,w=scan['shot'].shape
        mid=np.s_[h//2-2:h//2+3,w//2-2:w//2+3]
        self.ref=scan['y'][mid]
        self.A=basis[mid]
        for j,nav in enumerate(scan['nav'][1:],1):
            def loss(p):
                delta=self.ref*np.exp(1j*(self.A@p))[...,None]-nav
                return delta.ravel().view(float)
            self.p[j]=least_squares(loss,[np.angle(np.vdot(self.ref,nav)),0.,0.]).x
        self.bound()
    def bound(self):
        self.p=np.clip(self.p,[-1.5,-2,-2],[1.5,2,2])
    def update(self,gen,sigma,step,stage,correct):
        if not STRONG:
            return self.p,np.full(gen.shape,.8)
        shot=self.data['shot']
        def align():
            return self.data['y']*np.exp(-1j*np.sum(self.B*self.p[shot],axis=-1))[...,None]
        data=align()
        scale=self.data['noise']+.026*np.exp(-step/3.)
        if step>=2 and stage==0 and not correct:
            for j in range(1,len(self.p)):
                use=shot==j
                design=self.B[use]
                base=gen[use]
                obs=data[use]
                weight=1/(scale**2+(abs(obs-base)/3)**2)
                grad=design.T@(weight*(obs*base.conj()).imag).sum(1)
                H=design.T@(design*(weight*abs(base)**2).sum(1)[:,None])
                ref=self.ref*np.exp(1j*(self.A@self.p[j]))[...,None]
                nav=self.data['nav'][j]
                W=1/(self.data['nav_noise']**2+self.data['noise']**2)
                A=self.A.reshape(-1,3)
                grad+=A.T@((nav*ref.conj()).imag*W).sum(-1).ravel()
                H+=A.T@(A*((abs(ref)**2*W).sum(-1).reshape(-1,1)))
                self.p[j]+=.92*np.linalg.solve(H+np.eye(3)*1e-7,grad)
            self.bound()
            data=align()
        gain=1/(1+(abs(data-gen)/(4*scale))**4)
        gain[shot==0]=1
        return self.p,gain*min(.95,.15+35*sigma)
'''
prior = '''
from scipy.ndimage import gaussian_filter
class Prior:
    def __init__(self,scan):
        self.sd=scan['noise'].mean()
    def estimate(self,image,k,band,sigma,step,stage,correct):
        if not STRONG:
            return gaussian_filter(image,.32)
        x=image.astype(complex)
        smooth=gaussian_filter(x,1.25)
        unit=smooth/(abs(smooth)+1e-10)
        rot=x*unit.conj()
        x=unit*(rot.real+1j*.32*rot.imag)
        lam=max(1.65*self.sd,.12*sigma)
        # Dual projection for the isotropic complex TV proximal map
        q=np.zeros((2,*x.shape),complex)
        def div():
            return q[0]-np.roll(q[0],1,0)+q[1]-np.roll(q[1],1,1)
        for _ in range(5):
            v=x+div()
            for d in range(2):
                q[d]+=.124*(np.roll(v,-1,d)-v)
            q/=np.maximum(1,np.sqrt(np.sum(abs(q)**2,axis=0))/lam)
        x=x+div()
        return x*np.minimum(1,(abs(smooth)/(.018+sigma*.5))**2)
'''
if mode=='standalone':
    code='import numpy as np\n'+receiver+'''
def solve(scan):
    h,w=scan['shot'].shape
    v,u=np.indices((h,w))
    rec=Receiver(scan,np.stack([np.ones_like(v),-2*np.pi*(v-h//2)/h,-2*np.pi*(u-w//2)/w],-1))
    s=scan['sens']
    y=scan['y']*np.exp(-1j*(rec.B*rec.p[scan['shot']]).sum(-1))[...,None]
    x=np.zeros((h,w),complex)
    for _ in range(40):
        k=np.fft.fftshift(np.fft.fft2(x[...,None]*s,axes=(0,1),norm='ortho'),axes=(0,1))
        res=(y-k)*(scan['shot']>=0)[...,None]
        x+=np.sum(s.conj()*np.fft.ifft2(np.fft.ifftshift(res,axes=(0,1)),axes=(0,1),norm='ortho'),-1)
    return x,rec.p
'''
    Path('standalone.py').write_text(code.replace('STRONG','False'))
    exec(Path('standalone.py').read_text())
    sys.path.insert(0,str(Path.cwd()))
    exec(Path('smoke.py').read_text())
    assert np.isfinite(solve(dict(shot=shot,y=y,sens=s,nav=nav,noise=np.full(c,.003),nav_noise=.02))[0]).all()
else:
    assert mode in ('static','strong','adaptive')
    if mode=='adaptive':
        prior=prior.replace('x,1.25','x,min(1.,.032*min(x.shape))').replace('1.65*self.sd','1.15*self.sd').replace('1j*.32','1j*.52')
    for name,code in [('sampling',prior),('SAKE',receiver)]:
        path=Path(name+'.py')
        marker='# Editable implementation below\n'
        path.write_text(path.read_text().split(marker)[0]+marker+code.replace('STRONG',str(mode!='static')))
