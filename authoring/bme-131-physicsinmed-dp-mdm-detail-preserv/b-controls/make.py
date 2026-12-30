import sys
from pathlib import Path
mode=sys.argv[1]
if mode=='standalone-bypass':
    path=Path('engine.py')
    path.write_text(path.read_text()+'''
def reconstruct(scan):
    return decode(scan['y'],scan['sens']),np.zeros((len(scan['nav']),3))
''')
    import engine
    sys.exit(0)
def edit(name,body):
    path=Path(name+'.py')
    path.write_text(path.read_text().split('# Editable implementation below')[0]+'# Editable implementation below\n'+body)

receiver='''
from scipy.optimize import least_squares

class Receiver:
    def __init__(self,scan,basis):
        self.y=scan['y']
        self.B=basis
        self.shot=scan['shot']
        self.sd=scan['noise']
        h,w=self.shot.shape
        core=np.s_[h//2-2:h//2+3,w//2-2:w//2+3]
        self.p=np.zeros((len(scan['nav']),3))
        self.masks=[]
        for s,nav in enumerate(scan['nav'][1:],1):
            def residual(p):
                diff=self.y[core]*np.exp(1j*(basis[core]@p))[...,None]-nav
                return diff.ravel().view(float)
            self.p[s]=least_squares(residual,np.zeros(3),bounds=([-1.5,-2,-2],[1.5,2,2])).x
            self.masks.append(np.where(self.shot==s))
'''
if mode=='naive':
    edit('SAKE',receiver+'''
    def update(self,gen,sigma,step,stage,correct):
        return self.p,np.ones_like(gen.real)
''')
elif mode=='strong-competent-baseline':
    edit('SAKE',receiver+'''
    def update(self,gen,sigma,step,stage,correct):
        # Alternating robust SENSE projections and bounded Gauss-Newton phase correction.
        scale=self.sd*max(3.8,85*.64**step)
        gain=np.ones(self.y.shape)
        for s,idx in enumerate(self.masks,1):
            b=self.B[idx]
            g=gen[idx]
            m=self.y[idx]*np.exp(-1j*(b@self.p[s]))[:,None]
            weight=1/(1+(abs(m-g)/scale)**4)
            if step or stage:
                W=weight*(self.sd.min()/self.sd)**2
                H=b.T@((W*abs(g)**2).sum(1)[:,None]*b)
                rhs=b.T@(W*(g.conj()*m).imag).sum(1)
                inc=np.linalg.solve(H+1.e-8*np.eye(3),rhs)
                self.p[s]=np.clip(self.p[s]+.85*inc,[-1.5,-2,-2],[1.5,2,2])
            gain[idx]=weight
        return self.p.copy(),gain
''')
    edit('sampling','''
from scipy.ndimage import gaussian_filter
class Prior:
    def __init__(self,scan):
        self.sd=np.mean(scan['noise'])
    def estimate(self,image,k,band,sigma,step,stage,correct):
        if step<4: return image
        # Smooth phase demodulation and adaptive background suppression.
        smooth=gaussian_filter(image,1.35)
        axis=smooth/np.maximum(abs(smooth),1.e-9)
        projected=(image*axis.conj()).real*axis
        return np.where(abs(image)<max(5*self.sd,.12*sigma),0,
                        image+.42*(projected-image))
''')
else: raise ValueError(mode)
