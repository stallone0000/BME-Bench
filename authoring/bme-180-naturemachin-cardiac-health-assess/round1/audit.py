"""Run inside the task image with /tests and /validation mounted."""
import sys
from pathlib import Path
import numpy as np
import torch
sys.path[:0]=['/workspace','/tests']
import generator as gen
import verify
from network.backbone import encode
from network.estimator import phase,synth
from network.model import DenseHead

rx,weights,_=verify.load()
text=Path('/workspace/CONTRACT.md').read_text().split('| Subset |')[1]
rows=[row for row in text.splitlines() if row.startswith('| ')][:11]
assert len(rows)==11
for row,limit in zip(rows,[*verify.WORST,verify.LIMITS]):
    assert np.array_equal([float(s) for s in row.split('|')[2:-1]],limit)
print('66 contract limits agree')
r=np.random.default_rng(12)
outage=np.array([True,False])
zero=np.zeros((2,12,200))
for j in (3,4,13,14,39,40,41,104,105,106,102,115,116,187,188,199):
    z=zero.copy()
    z[0,8,j]=1.
    expected=1000/24*np.array([1/200,((40<=j<105)+(41<=j<=105))/65,
        40<=j<106, (102<=j<116)/14+(4<=j<14)/10,
        (116<=j<188)/72+(4<=j<14)/10,2/200])
    np.testing.assert_allclose(verify.metrics(z,zero,outage),expected)
for k,x in ((5,1.1e-5),(9,np.nan),(6,np.inf),(7,-4.0001)):
    z=zero.copy()
    z[0,k,30]=x
    try: verify.metrics(z,zero,outage)
    except ValueError: continue
    raise AssertionError('invalid output accepted')
print('16 impulse tests and 4 negative tests passed')
for seed in (verify.SEED,int(Path('/validation/verify.py').read_text().split('SEED = ')[1].splitlines()[0])):
    count=np.zeros(10,int)
    high,limb=0,0
    for groups,(ids,ref,x,lost,y) in gen.suite(seed):
        count[list(groups)]+=1
        outage=lost[:,ids!=12].all((1,2))
        assert not outage[0] and outage.sum()==8
        mask=np.where(outage)[0]
        assert np.all(mask[1::2]-mask[::2]==1) and np.all(mask[2::2]-mask[1:-1:2]>1)
        assert not lost[:,ids==12,3:7].any()
        assert (~lost[~outage][:,ids!=12,2:4].any(2)).any(1).all()
        assert not x[lost.repeat(25,axis=2)].any()
        assert not verify.metrics(y,y,outage).any()
        high=max(high,abs(y).max())
        a,b=y[:,0],y[:,1]
        limb=max(limb,abs(y[:,2:6]-np.stack([b-a,-(a+b)/2,a-.5*b,b-.5*a],1)).max())
    assert list(count)==[144]*4+[192]*6
    print(seed,count,'peak',high,'max limb error',limb)
# Forward model and separately coded oracle interpolation on independent off-grid inputs.
for i in range(100):
    x=np.array([r.uniform(-10,10),r.uniform(-1,1),r.uniform(-.22,.22),r.uniform(-11,11)])
    h=r.uniform(-1,1)
    d,e,s,q=x
    v=np.interp(np.arange(200)-d,[0,36,50-20*s,90+20*s,126+q,199+q],[0,36,50,90,126,199])
    l=e+.8*(h-e)*np.clip((v-90)/12,0,1)
    query=gen.grid(ref,i%2,l[None,None],v[None,None])[:,:12]
    np.testing.assert_allclose(synth(ref[i%2],x,h,False,1.),query,atol=1e-12,rtol=0)
print('100 independent off-grid synthesis comparisons passed')
with torch.no_grad():
    ids,ref,x,lost,y=gen.subject(928159,(gen.PAIRS[2],*gen.CONTACT[2],*gen.ACTIVITY[0]))
    z=encode(rx,torch.Tensor(x),torch.tensor(ids),torch.tensor(lost))
    def run(z,order):
        head=DenseHead().eval()
        head.load_state_dict(weights,strict=True)
        return torch.cat([head(z[k:k+1,order],torch.tensor(ids[order]),torch.tensor(lost[k:k+1,order]),torch.tensor(ref)) for k in range(32)])
    baseline=run(z,[0,1,2])
    assert torch.equal(baseline,run(z,[2,0,1]))
    future=z.clone()
    future[19:]=0
    alt=run(future,[0,1,2])
    assert torch.equal(alt[:19],baseline[:19]) and not torch.equal(alt[19:],baseline[19:])
    print('Channel permutation, fresh head and modified suffix prefix checks passed')
