import torch
import workloads
from recorder import calibrated
from ref_firmware import ReferenceFirmware
torch.set_num_threads(1)
fw=ReferenceFirmware()
def run(seed, model):
    workloads.COHORT=seed
    c=workloads.build_recording(workloads.REGIME_SPECS[0],fw)
    return tuple(x.detach().clone() for x in model.recover(*[c[k] for k in 'raw lost field spectrum envelope floor packet sigma'.split()]))
m=calibrated()
seeds=[167827,582021973]
outputs=[run(s,m) for s in seeds]
for s,(x,z) in zip(seeds,outputs):
    x2,z2=run(s,m)
    assert torch.equal(x.view(torch.int32),x2.view(torch.int32)) and torch.equal(z.view(torch.int32),z2.view(torch.int32))
    print(s,'waveform and telemetry bitwise equal',flush=True)
