import torch
from recorder import calibrated
from inverse import synchronize
from workloads import build_recording, REGIME_SPECS
from ref_firmware import ReferenceFirmware

torch.set_num_threads(1)
fw=ReferenceFirmware()
m=calibrated()
for spec in REGIME_SPECS:
    count=0
    for i in range(12):
        c=build_recording(spec,fw,i)
        x, y=synchronize(m,*[c[k] for k in 'raw lost field spectrum envelope floor packet'.split()])
        target=c['complete'][0]
        err=(y*target).sum(-1)/y.norm(dim=-1)/target.norm(dim=-1)
        bad=(err<.999)
        if bad.any():
            print(c['rid'],i,bad.nonzero().tolist(),flush=True)
            count+=1
    print(c['name'],count,flush=True)
