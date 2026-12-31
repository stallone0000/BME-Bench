import numpy as np
from workloads import make_quality_suite_192
import torch
from pathlib import Path
def load(src):
    scope={'np':np,'torch':torch}
    exec("def recover(x):\n"+src.split('        from scipy.fft')[0]+"        return x",scope)
    return scope["recover"]
ref=load(Path('/solution/codec').read_text())
control=load(Path('/controls/front').read_text())
for seed in (11357611,365564680986871,555529962535326,954326949124798):
    data=make_quality_suite_192(seed)
    target=data['x_shuffled']
    obs=torch.from_numpy(data['observed'])
    u=ref(obs).numpy()
    legacy=control(obs).numpy()
    print(seed,"max absolute numerical error",abs(u-target).max(),"rows with different estimates",np.sum(np.any(legacy!=u,axis=1)))
    assert abs(u-target).max()<1e-5
    if seed in (11357611,365564680986871):
        assert np.array_equal(u,legacy)
