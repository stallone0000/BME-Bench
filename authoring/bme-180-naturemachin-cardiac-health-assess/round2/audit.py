import ast
import sys
from pathlib import Path
import numpy as np
import torch
sys.path[:0]=['/workspace','/tests']
import generator as gen
import verify
from network.backbone import encode,load_receiver
from network.estimator import synth, schedules
from network.model import DenseHead

rx,weights=load_receiver()
text=Path('/workspace/CONTRACT.md').read_text().split('| Subset |')[1]
rows=[row for row in text.splitlines() if row.startswith('| ')][:11]
assert len(rows)==11
for row,(name,limit) in zip(rows,verify.CEILINGS.items()):
    assert row.split('|')[1].strip()==name
    assert np.array_equal([float(s) for s in row.split('|')[2:-1]],limit)
print('66 contract limits agree')
z=np.zeros((12,200))
for j in range(200):
    x=z.copy()
    x[8,j]=1.
    expected=1000/12*np.array([1/200,40<=j<106, (102<=j<116)/14+(4<=j<14)/10,
        (124<=j<180)/56+(4<=j<14)/10])
    np.testing.assert_allclose(verify.beat_metrics_and_physics(x,z)[0],expected)
for k,x in ((2,1.1e-5),(3,1.1e-5),(4,1.1e-5),(5,1.1e-5),(7,-4.0001)):
    q=z.copy()
    q[k,30]=x
    _,amp,limb=verify.beat_metrics_and_physics(q,z)
    assert amp>verify.AMP_LIMIT_MV or limb>verify.LIMB_TOL_MV
print('200 impulse tests and 5 negative tests passed')
assert schedules().shape==(32,4200)
assert np.all(np.sum(schedules()!=0,axis=0)==16)
def suite_seeds(name):
    return ast.literal_eval(Path('/',name,'generator.py').read_text().split('BASE_SEEDS = ')[1].splitlines()[0])
for seed in (gen.BASE_SEEDS,suite_seeds('validation'),suite_seeds('holdout'),suite_seeds('pilot')):
    gen.BASE_SEEDS=seed
    high=limb=overlap=transitions=0
    records=set()
    for spec in gen.iter_all_specs():
        rec=gen.generate_recording(*spec)
        records.add(rec['rec_id'])
        ids,ref,x,lost,y=(rec[i] for i in ('ids','calibration','signals','lost','targets'))
        active=rec['active']
        boundaries=np.flatnonzero(np.diff(active.astype(int)))+1
        assert not active[0] and not active[-1] and active.sum()==16 and len(boundaries)==4
        assert np.all((np.diff(boundaries)[::2]>=6)&(np.diff(boundaries)[::2]<=10))
        outage=lost[:,ids!=12].all((1,2))
        overlap+=np.sum(active&outage)
        transitions+=outage[boundaries].sum()
        assert not outage[0] and outage.sum()==8 and np.array_equal(outage,rec['is_outage'])
        mask=np.where(outage)[0]
        assert np.all(mask[1::2]-mask[::2]==1) and np.all(mask[2::2]-mask[1:-1:2]>1)
        assert not lost[:,ids==12,3:7].any()
        assert (~lost[~outage][:,ids!=12,2:4].any(2)).any(1).all()
        assert not x[lost.repeat(25,axis=2)].any()
        high=max(high,abs(y).max())
        a,b=y[:,0],y[:,1]
        limb=max(limb,abs(y[:,2:6]-np.stack([b-a,-(a+b)/2,a-.5*b,b-.5*a],1)).max())
    assert len(records)==1152 and high<4 and limb<1e-10
    print(seed,'peak',high,'limb error',limb,'active outages',overlap,'transitions during outages',transitions)
with torch.no_grad():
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
    rx2=encode(rx,torch.Tensor(x[:19]),torch.tensor(ids),torch.tensor(lost[:19]))
    torch.testing.assert_close(z[:19],rx2,rtol=1e-5,atol=1e-5)
    print('Frozen receiver no suffix influence')
