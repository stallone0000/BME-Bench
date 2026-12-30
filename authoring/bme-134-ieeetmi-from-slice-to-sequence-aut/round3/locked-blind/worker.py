import sys, pickle, json, random, resource, copy
import numpy as np
import torch
torch.set_num_threads(1)
torch.manual_seed(0)
random.seed(0)
np.random.seed(0)
sys.path.insert(0,sys.argv[1])
import evaluation_hook as core
import decoder,box_ops
counts=[0]*5

def guard(fn,i):
    def call(*args,**kwargs):
        counts[i]+=1
        if i>=2:
            before=copy.deepcopy(args)
        result=fn(*args,**kwargs)
        if i>=2:
            def check(x,y):
                if isinstance(x,(list,tuple)):
                    assert len(x)==len(y)
                    for a,b in zip(x,y): check(a,b)
                else: assert np.array_equal(x,y)
            check(args,before)
            if result is not None and np.iscomplexobj(result): raise ValueError('complex')
        return result
    return call

decoder.Decoder.layer=guard(decoder.Decoder.layer,0)
decoder.box_postprocess=guard(decoder.box_postprocess,1)
decoder.refine=guard(decoder.refine,2)
core.associate=guard(core.associate,3)
core.finish=guard(core.finish,4)
model=core.Decoder().eval()
with open('inputs','rb') as src, open('outputs','x') as dst:
    for k in range(96):
        out=core._track_volume_single_direction(model,*pickle.load(src))
        assert counts[:4]==[18*(k+1)]*4 and (not len(out) or counts[4])
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>=3*1024**2: raise MemoryError()
        print(json.dumps(out.tolist(),allow_nan=False),file=dst,flush=True)
