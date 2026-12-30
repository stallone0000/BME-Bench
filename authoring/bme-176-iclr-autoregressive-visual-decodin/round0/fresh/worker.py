import contextlib
import sys
import numpy as np
import torch

sys.path.insert(0, '.')
with contextlib.redirect_stdout(sys.stderr):
    from calibration import instrument
    from inverse import infer
    torch.manual_seed(11)
    torch.use_deterministic_algorithms(True)
    model=instrument()
    calls=[0,0]
    def record(*args):
        calls[0]+=1
    model.blocks[0].register_forward_hook(record)
    quant=model.vae_quant_proxy[0]
    def monitor(fn):
        def counted(*args,**kwargs):
            calls[1]+=1
            return fn(*args,**kwargs)
        return counted
    quant.embed_to_fhat=monitor(quant.embed_to_fhat)
    quant.get_next_autoregressive_input=monitor(quant.get_next_autoregressive_input)
    for line in sys.stdin:
        with np.load('input.npz',allow_pickle=False) as arrays:
            p={k:v.item() if v.ndim==0 else v for k,v in arrays.items()}
        n=p['eeg'].shape[1]
        pr,m=infer(p)
        for x,shape in ((pr,(n,6,6)),(m,(n,6,8))):
            if type(x) is not np.ndarray or x.shape!=shape or x.dtype not in (np.float32,np.float64):
                raise TypeError('Unexpected array')
        chunks=[]
        for e in torch.tensor(m.reshape(-1,8),dtype=torch.float32).split(96):
            calls[:]=[0,0]
            y=model.render(e)
            if type(y) is not torch.Tensor or y.dtype!=torch.float32 or y.shape!=(len(e),4,8,8):
                raise TypeError('Unexpected field')
            if not all(calls): raise ValueError('Missing instrument call')
            chunks.append(y.detach().cpu().clone())
        for out in (pr.astype('d'),m.astype('d'),torch.cat(chunks).numpy()):
            sys.__stdout__.buffer.write(out.tobytes())
        sys.__stdout__.buffer.flush()
