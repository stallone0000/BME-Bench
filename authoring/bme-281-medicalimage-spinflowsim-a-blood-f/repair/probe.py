import numpy as np
import syn

rng = np.random.default_rng(982114)
v,t,m = 512,8,78
x = np.linspace(-1.,1.,v)
X = x[:,None,None]
a,c = rng.uniform(-.16,.16,(2,t,m))
gain = 1 + a-a.mean(0) + X*(c-c.mean(0))
s = rng.uniform(.12,1.,(v,t,m))
valid = np.ones_like(s, dtype=bool)
noise = .0062
def check(label):
    err = abs(syn.gain_fit(s*gain,s,valid,x,noise)-gain)
    assert err.max() < 1e-9
    print(label, 'mae',err.mean(), 'maximum', err.max(), 'columns with mae > 0.001', (err.mean(0)>.001).sum())
check('affine')
for i in range(t):
    for j in range(m):
        length = rng.integers(14,42)
        start = rng.choice([0, v-length, rng.integers(v-length+1)])
        part = gain[start:start+length,i,j]
        part += -.24 if part.mean()>1 else .24
check('narrow')
b = np.linspace(150,850,12)
f = np.linspace(0,.5,v)[:,None,None]
d = rng.uniform(.2,3,(v,1,1))
d[0],d[-1]=.2,3.
y = (1-f)*gain[:,:,:len(b)]*np.exp(-b*d/1000)
f1,d1 = syn.init_tissue(y,gain[:,:,:len(b)],b,valid[:,:,:len(b)],noise)
print('full box maximum errors', abs(f-f1).max(),abs(d-d1).max())
assert abs(f-f1).max()<1e-8 and abs(d-d1).max()<1e-8
