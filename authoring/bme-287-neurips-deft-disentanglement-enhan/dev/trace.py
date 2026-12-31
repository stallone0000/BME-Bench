from collections import Counter
import sys
sys.path[:0]=['/workspace','/tests']
import torch
import numpy as np
from model import GaussianBranchDisentangler as Branch
from phantom_b import generate_cohort, COHORT_SPECS
torch.set_num_threads(2)
torch.manual_seed(0)
data=generate_cohort(COHORT_SPECS[0])
args=Branch.prepare(data['query_eeg'],data['query_maps'],data['cal'])
args=[torch.as_tensor(x,dtype=torch.float32) for x in args]
trace=Counter()
for gate in (6,-20):
    model=Branch(6,num_transition_components=2,remove_gate_init=gate).eval()
    if gate==6:
        for name,layer in model.named_children():
            if name.startswith('layer'):
                layer.register_forward_hook(lambda mod,inputs,output,n=name: trace.update([n]))
                if layer.filter_generator is not None:
                    layer.filter_generator.register_forward_hook(lambda mod,inputs,output,n=name:trace.update([n+'_predict']))
    c,s=model.decode(*args)
    c,s = c.numpy().astype(float),s.numpy().astype(float)
    x,y = data['query_C'].astype(float),data['query_S'].astype(float)
    def rms(x): return np.sqrt(np.mean(x*x))
    d = s[:,None]+np.exp(.5*s[:,None])*c-y[:,None]-np.exp(.5*y[:,None])*x
    print('gate', gate, 'suppression', rms((c-x)[x<-.35]), 'reconstruction', rms(d))
print(trace)
assert [trace[f'layer{i}_{branch}'] for i,branch in enumerate(['static','dynamic']*2,1)]==[1]*4
assert trace['layer2_dynamic_predict']==trace['layer4_dynamic_predict']==16
