import sys
import numpy as np
import torch
sys.path.insert(0,'/workspace')
import blocks
torch.set_num_threads(1)
torch.manual_seed(71)
ref = blocks.Backbone().load_calibration('calibration.bin')
import alignment, decoder

model = decoder.Monitor().load_calibration('calibration.bin').eval()
assert isinstance(model,blocks.Backbone)
def intact():
    assert [(n,type(m)) for n,m in model.named_modules() if n]==[(n,type(m)) for n,m in ref.named_modules() if n]
    a,b = model.state_dict(),ref.state_dict()
    assert a.keys()==b.keys()
    for k,v in a.items():
        assert v.dtype==b[k].dtype and torch.equal(v,b[k])
    assert all(not m.training for m in model.modules())

intact()
calls = []
original = alignment.EA_online
def logged(x,R,sample_num):
    before = np.array(R,copy=True)
    snap = np.array(x,copy=True)
    result = original(x,R,sample_num)
    calls.append((snap,before,sample_num,result.copy()))
    return result
alignment.EA_online = logged
stream = alignment.Stream()
R = np.zeros((20,20))
layers = 'embedding channel_embedding temporal_transformer spatial_transformer spatial_attn_pool classifier'.split()
traces = {k:[] for k in layers}

def capture(k):
    def pre(module,args,kwargs):
        arg = args[0] if args else next(iter(kwargs.values()))
        traces[k].append(arg.clone())
    def post(module,args,out):
        traces[k].append((out[1] if k=='classifier' else out).clone())
    module = getattr(model,k)
    module.register_forward_pre_hook(pre,with_kwargs=True)
    module.register_forward_hook(post)
for k in layers:
    capture(k)

def send(x):
    sys.stdout.buffer.write(x.tobytes())

for j in range(6):
    packet = {}
    for key,shape in zip('y valid modes pilot aux basis sigma'.split(),[(20,1024),(20,1024),(20,8),(1024,),(2,1024),(9,1024),(20,1)]):
        dtype = np.dtype(bool if key=='valid' else float)
        packet[key] = np.frombuffer(sys.stdin.buffer.read(int(np.prod(shape))*dtype.itemsize),dtype).reshape(shape).copy()
    result = stream.step(packet)
    assert isinstance(result,tuple) and len(result)==3
    for v in result:
        assert isinstance(v,np.ndarray) and v.shape==(20,1024) and v.dtype==np.float64 and np.isfinite(v).all()
    x,g,z = result
    assert len(calls)==1
    used,prev,num,after = calls.pop()
    assert num==j and np.array_equal(x,used)
    assert (prev.shape==R.shape or (j==0 and prev.ndim==0)) and np.allclose(prev,R,rtol=1e-10,atol=1e-8)
    centered = x-x.mean(1,keepdims=True)
    R = (R*j+centered@centered.T/1023)/(j+1)
    assert after.shape==R.shape and np.allclose(after,R,rtol=1e-10,atol=1e-8)
    for v in result:
        send(np.asarray(v))
    with torch.inference_mode():
        out = model(torch.tensor(z.copy(order='C'),dtype=torch.float32)[None,None])
        intact()
        assert isinstance(out,tuple) and len(out)==3
        assert all(len(a)==2 for a in traces.values())
        shapes = [(1,8,40),(1,20),(1,2)]
        raw,tem,spa = (1,20,1024),(1,8,40),(1,20,40)
        shapes += [raw,tem,raw,spa,tem,tem,spa,spa,spa,(1,20,1),(1,80),(1,2)]
        for v,shape in zip(list(out)+sum(traces.values(),[]),shapes):
            assert isinstance(v,torch.Tensor) and v.device.type=='cpu' and v.dtype==torch.float32 and v.shape==shape
            send(v.detach().numpy())
        for a in traces.values():
            a.clear()
    sys.stdout.buffer.flush()
