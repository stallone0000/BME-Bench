"""Check the frozen signal path and the effect of counterpart removal."""
from collections import Counter
import sys
sys.path[:0] = ['/workspace','/frozen']
import numpy as np
import torch
import generator as g
from fixed_model import GaussianBranchDisentangler as Branch
from model import GaussianBranchDisentangler as Adapter
from run_verifier import _score_cohort
d=g.generate_cohort(*g.COHORT_SPECS[1],n_query=48,n_cal=96)
args=Adapter.prepare(d.eeg,d.maps,(d.cal_eeg,d.cal_maps,d.cal_C,d.cal_S))
obs=tuple(torch.tensor(x,dtype=torch.float32) for x in args)
def deploy(off):
    torch.manual_seed(0)
    net=Branch(6,num_transition_components=2,remove_gate_init=6).eval()
    count=Counter()
    def record(name):
        def hook(*args):
            count[name]+=1
        return hook
    for name,layer in net.named_modules():
        if name.startswith('layer') and ('.' not in name or name.endswith('.filter_generator')):
            layer.register_forward_hook(record(name))
    if off:
        for name,par in net.named_parameters():
            if name.startswith('remove_gate'):
                par.data.fill_(-20)
    c,s=net.decode(*obs)
    print('gates disabled',off,'executed',count)
    assert sorted(count.values())==[1,1,1,1,16,16]
    err,_,metrics=_score_cohort(c.numpy(),s.numpy(),d.C,d.S)
    assert err is None,err
    print(metrics)
    return metrics['reconstruction']
assert deploy(False)<deploy(True)
