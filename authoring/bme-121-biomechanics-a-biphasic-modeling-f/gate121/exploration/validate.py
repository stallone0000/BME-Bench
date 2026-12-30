from workloads import design
import numpy as np
src=open('fit.py').read()
exec(src[:src.index('    def objective')]+'''    return D,r,transform,basis,features,residual''')
pairs=[]
for seed,i,*m in np.loadtxt('/scripts/exploration/materials.txt'):
    _,n,a,h,*truth=design[int(i)]
    c=dict(n=n,a0=a,b0=a+h)
    basis=transfer(c,np.array(m))
    reference=transfer(c,np.array(truth))[-1]
    pairs.append((np.array(m),basis,reference))
code=open('/scripts/exploration/tune.py').read().split('for w in [')[0].split('from scipy.optimize import minimize\ndef solve')[-1]
exec('from scipy.optimize import minimize\ndef solve'+code.replace('f**16','f**power').replace('16*f**15','power*f**(power-1)').replace('residual)=pair','residual),ref=pair').replace('    return [abs(b).mean() for b in z]','    return [abs(b).mean() for b in ref(features(len(r[2])//8,m*np.exp((transform@u)@basis)))]'))
for power,g,h,phi,p,q,w in [(24,.515,1.19,.8,7.5,10.5,2.5),(24,.515,1.19,.86,8.25,10.8,2.5),(24,.515,1.19,.9,8.6,11,2.5),(24,.515,1.19,.9,8.8,11.5,2.5),(24,.515,1.19,.9,9,11.5,2.5),(24,.515,1.19,.95,9.5,11.5,2.5)]:
    budget=[g,.475,phi,.955 if power>16 else .935,1.18,h]
    v=np.array([solve(pair,budget,np.array([.65,.5,p,q,.5,w])) for pair in pairs])
    for x in np.split(v,2):
        print(power,g,h,phi,p,q,w,x.mean(0).round(5),x.max(0).round(5),flush=True)
