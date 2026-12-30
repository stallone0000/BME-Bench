import sys, io, struct
import numpy as np
import torch
from pathlib import Path
sys.path.insert(0,'/workspace')
import blocks
torch.set_num_threads(1)
torch.manual_seed(372)
np.random.seed(372)
base = blocks.Backbone
path = Path('/workspace/calibration.bin')
ref = base().load_calibration(path)
import alignment, decoder
assert issubclass(decoder.Monitor,base)
model = decoder.Monitor()
base.load_calibration(model,path)
model.eval()
layers = 'embedding channel_embedding temporal_transformer spatial_transformer spatial_attn_pool classifier'.split()
calls = {}
def record(name):
    def hook(module,args,result):
        assert name not in calls and not module.training
        calls[name] = (args[0].clone(),(result[-1] if name=='classifier' else result).clone())
    return hook
for name in layers:
    getattr(model,name).register_forward_hook(record(name))

def intact():
    assert [(k,type(v)) for k,v in list(model.named_modules())[1:]] == [(k,type(v)) for k,v in list(ref.named_modules())[1:]]
    for method in ('named_parameters','named_buffers'):
        left,right = [dict(getattr(m,method)()) for m in (model,ref)]
        assert left.keys()==right.keys()
        for k,v in left.items():
            assert v.dtype==right[k].dtype and torch.equal(v,right[k])
ea = alignment.EA_online
history = []
def checked(x,R,sample_num):
    assert not history and sample_num==window
    prev = np.array(R,copy=True)
    assert prev.shape==(20,20) or (window==0 and prev.ndim==0 and prev==0)
    saved = x.copy()
    r = ea(x,R,sample_num)
    history.append((saved,np.broadcast_to(prev,(20,20)),r.copy()))
    return r
alignment.EA_online = checked
stream = alignment.Stream()
for window in range(6):
    size, = struct.unpack('<I',sys.stdin.buffer.read(4))
    packet = dict(np.load(io.BytesIO(sys.stdin.buffer.read(size)),allow_pickle=False))
    history.clear()
    result = stream.step(packet)
    assert isinstance(result,tuple) and len(result)==3
    for a in result:
        assert isinstance(a,np.ndarray) and a.shape==(20,1024) and a.dtype==np.float64 and np.isfinite(a).all()
    assert len(history)==1 and np.array_equal(history[0][0],result[0])
    refs = history[0][1:]
    assert all(r.shape==(20,20) for r in refs)
    calls.clear()
    intact()
    with torch.inference_mode():
        out = model(torch.tensor(result[2],dtype=torch.float32)[None,None])
        assert isinstance(out,tuple) and len(out)==3 and len(calls)==6
        for v,shape in zip(out,[(1,8,40),(1,20),(1,2)]):
            assert isinstance(v,torch.Tensor) and v.device.type=='cpu' and v.dtype==torch.float32 and tuple(v.shape)==shape
        trace = [v for k in layers for v in calls[k]]
        intact()
        for a in (*result,*refs):
            sys.stdout.buffer.write(np.asarray(a,dtype='<f8').tobytes())
        for v in (*out,*trace):
            sys.stdout.buffer.write(v.float().numpy().tobytes())
        sys.stdout.buffer.flush()
