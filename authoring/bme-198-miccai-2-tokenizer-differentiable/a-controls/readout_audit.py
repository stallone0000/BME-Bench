from hidden_phantoms import build_readout_autograd_cases
from hidden_reference import ref_series_pack,ref_response
from codec import tta, reader
import torch
for case in build_readout_autograd_cases():
    def run(pack,read):
        args = [case[k].clone().requires_grad_() for k in ['x','field','masses','gates','questions']]
        values, prior = pack(*args[:4])[:2]
        result=[read(v[None],args[-1],prior) for v in values]
        out=[torch.stack(batch) for batch in zip(*result)]
        loss=sum((case[k]*v).sum() for k,v in zip(['cz','cy','cj'],out))
        return out + list(torch.autograd.grad(loss,args))
    actual=run(reader.series_pack,tta.response)
    ref=run(ref_series_pack,ref_response)
    for a,b in zip(actual,ref):
        torch.testing.assert_close(a,b,rtol=2e-8,atol=2e-9)
    print(case['name'],max((a-b).abs().max().item() for a,b in zip(actual,ref)))
    if case['name']=='delayed_after_clearance':
        print('arterial gradient',actual[3][:,7:14,:,3].abs().max().item())
        assert actual[3][:,7:14,:,3].abs().max() > 0
