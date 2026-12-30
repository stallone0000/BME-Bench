import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth

t = np.arange(960)
f = t[::2]
knots = np.linspace(0,958,5)

def contact(r, period, width, rebound=.32, skew=1):
    y = np.zeros(960)
    b = (42 if period>=64 else 35)-period
    while b<1010:
        x = t-round(b)
        w = width*r.uniform(.99,1.01)
        g = lambda c,s: np.exp(-.5*((x-c)/s)**2)
        y += r.uniform(.99,1.01)*(g(0,np.where(x<0,w,w*skew))+rebound*g(14,4.6)-.04*g(9,2.3)+.12*g(5,9))
        b += period*(1+.025*np.sin(b/91)+r.normal(0,.008))
    y = (y-y.mean())/y.std()
    return y,np.diff(y,prepend=y[0]),smooth(y,2.6,radius=10,mode='nearest')

groups = ['field_motion','wrist_noise','face_noise','clock_reversal','regional_dropout',
          'wrist_occlusion','face_occlusion','shared_rise','shared_rebound',
          'wrist_mimic','face_mimic','combined']

def acquire(g,i):
    r = np.random.default_rng([702519,g,i])
    period = [63,64,65,63.5,64.5][i]
    y,e,u = contact(r,period,r.uniform(5.05,5.45),r.uniform(.16,.26),r.uniform(1.08,1.16))
    d = r.uniform(-4.55,4.55,5)
    if g==3:
        d = (-1.)**(i+np.arange(5))*r.uniform(3.8,5,5)
        d[0] = (-1.)**i*5
    face = np.interp(f+np.interp(f,knots,d),t,u)
    points = np.flatnonzero((y[1:-1]>y[:-2])&(y[1:-1]>y[2:])&(y[1:-1]>1))+1
    shared = points[[3,8,11]]+(10 if g==8 else -6)
    data = {}
    for tag,x,grid in [('e',e,t),('r',face,f)]:
        wrist = tag=='e'
        n = len(x)
        field = np.column_stack([np.ones(12),r.permutation(np.linspace(-1.5,1.5,12))])
        pulse = (r.permutation(np.tile([-1.,1.],6)) if wrist else np.tile([-.7,1.45,-.45],4))*r.uniform(.75,1.25,12)
        basis = np.column_stack([pulse,field])
        motion = smooth(r.normal(size=(n,2)),4,axis=0)*4
        motion[:,0] += np.sin(grid*.102+grid**2*.00001)
        sd = (.009 if wrist else .039)*r.uniform(.55,1.55,(1,12))*(1+.28*np.sin(grid[:,None]/57+r.random(12)*6))
        if g==(1 if wrist else 2):
            sd *= 1.85
        values = x[:,None]*pulse+(3 if g==0 else .55)*(motion@field.T)+sd*r.normal(size=sd.shape)
        valid = r.random(values.shape)>.035
        for _ in range(16 if g==4 else 4):
            a = r.integers(n-40)
            valid[a:a+40,r.choice(12,3,replace=False)] = False
        if g in (5 if wrist else 6,11):
            for a in r.choice(np.arange(50,910,70),4,replace=False):
                valid[(grid>=a)&(grid<a+(12 if wrist else 22))] = False
        if g in (7,8,11):
            for a in shared:
                valid[abs(grid-a)<(3 if wrist else 5)] = False
        mimic = g in (9 if wrist else 10,11)
        for j in range(28 if mimic else 15):
            length = r.integers(5,22)
            a = r.integers(n-length)
            correlated = mimic and j%2==0
            cols = r.choice(12,5 if correlated else 2,replace=False)
            direction = pulse[cols] if correlated else r.normal(size=len(cols))
            burst = np.hanning(length)*r.choice([-1.,1.])*(.12 if wrist else .55)
            values[a:a+length,cols] += burst[:,None]*direction
        if wrist:
            values = np.rint(values*512)/512
        values[~valid] = 0
        for key,v in zip(('value','basis','sd','valid'),(values,basis,sd,valid)):
            data[tag+'_'+key] = v
    return data,y,d
