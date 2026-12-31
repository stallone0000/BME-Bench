import evaluate as ev
import numpy as np
from model.norm_ms_quantizer import NormMSVectorQuantizer
from model.standard_1020_chorder import standard_1020
rng=np.random.default_rng(1853391341)
frames,truth=ev.generate_recording(rng,dict(ev.build_regime_specs()[0],T=2))
m=NormMSVectorQuantizer()
assert standard_1020==ev.REF_STANDARD_1020
P=np.eye(5)[truth['x_true']]
C=m.decode(P,frames[0]['book'],frames[0]['kernels'])
np.testing.assert_allclose(C,truth['C_true'],atol=1e-12)
D=rng.normal(size=C.shape)
A=rng.uniform(0,10,(2,90,3))
got=ev.power_losses(frames,truth,D,A)
t,k,q=truth['outage_events'][0]
f=frames[t]
paths=np.indices([5]*4).reshape(4,-1)
z,a,b,c=paths
atoms=ev.compute_scale_embeddings(f['book'],f['kernels'])
coef=atoms[0,truth['x_true'][t,0]]+sum(atoms[i+1,x] for i,x in enumerate(paths))
band=np.linalg.norm(coef.reshape(-1,3,2),axis=2)
volts=np.sum((D-C)**2,axis=2)
rhythm=np.sum((A-truth['B_true'])**2,axis=2)
for i in ev.REF_TOPO['zone_chs'][k]:
 node=52+i
 prob=q[z].copy()
 for x,y in ((c,b),(b,a),(a,z)):
    prob*=f['local_p'][node-4,y,x]
    node=ev.REF_TOPO['parents'][node]
 np.testing.assert_allclose(prob.sum(),1)
 volts[t,i]=np.sum(prob[:,None]*(coef-D[t,i])**2)
 rhythm[t,i]=np.sum(prob[:,None]*(band-A[t,i])**2)
ref=np.array([volts.mean()/2,rhythm.mean()/2])
np.testing.assert_allclose(ref,got,atol=1e-11,rtol=0)
print("checked one-hot decode and 625-path squared losses",ref,got)

# Directly sum latent zone histories on the two-second gaps and blackout.
frames,truth=ev.generate_recording(rng,ev.build_regime_specs()[3])
x=truth['x_true']
p=rng.dirichlet(np.ones(5),size=(len(frames),142))
loss=[]
from itertools import product
events={(t,k) for t,k,_ in truth['outage_events']}
for t,k,_ in truth['outage_events']:
 start=t
 while (start-1,k) in events:
    start-=1
 mass=np.zeros(5)
 for hist in product(range(5),repeat=t-start+1):
    for root in range(5):
        weight=frames[t]['global_p'][x[t-1,0],root] if not frames[t]['names'] else float(root==x[t,0])
        prev=x[start-1,k+1] if start else 0
        for j,cur in enumerate(hist,start):
            weight*=frames[j]['zone_p'][k,root if j==t else x[j,0],prev,cur]
            prev=cur
        mass[prev]+=weight
 np.testing.assert_allclose(mass.sum(),1)
 loss.append(mass@np.sum((np.eye(5)-p[t,k+1])**2,axis=-1))
actual=ev.outage_loss(frames,truth,p)
np.testing.assert_allclose(actual,np.mean(loss),rtol=0,atol=1e-12)
print("outage history enumeration",actual,np.mean(loss))
