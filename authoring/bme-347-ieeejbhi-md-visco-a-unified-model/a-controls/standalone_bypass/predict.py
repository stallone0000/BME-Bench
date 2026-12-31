"""Independent waveform producer with reference-quality statistical inference."""
import numpy as np
import torch
from inverse import track, interpolate, refine


def predict(record):
    batch = {k:torch.as_tensor(v) for k,v in record.items()}
    batch['state'] = track(batch)
    w = interpolate(*batch['state'][:2])
    x = record['bank']
    bank = (x-x.mean(2,keepdims=True))/np.sqrt(x.var(2,keepdims=True)+1.e-5)
    def synth(templates):
        out = w@templates
        return (out-out.min(1,keepdims=True))/np.ptp(out,axis=1,keepdims=True)
    a = synth(bank[:,1])
    batch['x'] = torch.from_numpy(a[:,None,:])
    p = refine(batch)
    return synth(bank[:,0]), p[:,1:] + (p[:,0:1]-p[:,1:])*a
