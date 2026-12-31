from time import monotonic
import torch,numpy as np
import phantom_sim as new, original as old
for i in [0,5]:
    outputs=[]
    for impl in (old,new):
        start=monotonic()
        data=impl.generate_hidden_case(impl.get_12_regime_specs()[i])
        outputs.append({(k,v):x for k,vals in data.items() for v,x in vals.items() if isinstance(x,np.ndarray)})
        print(i,impl.__name__,monotonic()-start,torch.cuda.max_memory_allocated()/2**20)
    assert outputs[0].keys()==outputs[1].keys()
    for k,x in outputs[0].items():
        assert np.array_equal(x,outputs[1][k]),(k, np.max(np.abs(x-outputs[1][k])))
    print('identical',len(outputs[0]))
