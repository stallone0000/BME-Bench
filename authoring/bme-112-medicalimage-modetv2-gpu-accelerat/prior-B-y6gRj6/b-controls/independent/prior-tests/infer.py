import sys, resource, json
import numpy as np
import torch
sys.path.append('/workspace')
import operators
launch=operators._kernel
import pyramid
assert issubclass(pyramid.ProjectionLayer,torch.nn.Module)
assert issubclass(pyramid.RegHead,torch.nn.Module)
for index,spacing in enumerate(json.loads(sys.argv[1])):
    calls=[]
    def counted(*args):
        calls.append(args[6:9])
        return launch(*args)
    operators._kernel=counted
    pair=torch.from_numpy(np.load(f'{index}.npy',allow_pickle=False)).cuda()
    torch.manual_seed(0)
    out=pyramid.register(pair,tuple(spacing),audit=True)
    pyramid.check(out,(2,3,*pair.shape[2:]))
    assert calls==[tuple(n//factor for n in pair.shape[2:]) for factor,k in [(4,4),(2,4),(1,5)] for _ in range(k)]
    np.save(f'out{index}.npy',out.cpu().numpy(),allow_pickle=False)
    del out,pair
torch.cuda.synchronize()
with open('peak.json','w') as f:
    json.dump([resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,torch.cuda.max_memory_reserved(0)],f)
