import sys, io, struct
import numpy as np
import torch
from tracegraph import attach,tensor

sys.path.insert(0,'/workspace')
import blocks
import alignment
from decoder import Monitor

def require(ok,what):
    if not ok:
        raise ValueError(what)

torch.set_num_threads(1)
torch.manual_seed(923)
calls = []
original = alignment.EA_online
def logged(x,R,sample_num):
    before = np.array(R,copy=True)
    result = original(x,R,sample_num)
    calls.append((x.copy(),before,sample_num,result.copy()))
    return result
alignment.EA_online = logged
stream = alignment.Stream()
model = Monitor()
require(isinstance(model,blocks.Backbone),'Backbone')
blocks.Backbone.load_calibration(model,'calibration.bin')
frozen = blocks.Backbone().load_calibration('/tests/calibration.bin')
layers = dict(model.named_modules())
trace = {}
attach(model,trace)
ref = np.zeros((20,20))
for j in range(6):
    raw = sys.stdin.buffer.read(struct.unpack('<I',sys.stdin.buffer.read(4))[0])
    with np.load(io.BytesIO(raw)) as data:
        packet = dict(data)
    result = stream.step(packet)
    require(isinstance(result,tuple) and len(result)==3,'step tuple')
    for arr in result:
        require(isinstance(arr,np.ndarray) and arr.shape==(20,1024) and arr.dtype==np.float64 and np.isfinite(arr).all(),'step array')
    x,g,z = [np.array(a,copy=True) for a in result]
    require(len(calls)==1,'EA count')
    xx,prior,num,updated = calls.pop()
    require(np.array_equal(x,xx) and num==j and np.allclose(prior,ref,atol=1e-8,rtol=1e-10),'EA arguments')
    ref = (j*ref+np.cov(x))/(j+1)
    require(updated.shape==ref.shape and np.allclose(updated,ref,atol=1e-8,rtol=1e-10),'EA result')
    with torch.inference_mode():
        out = model(tensor(z))
        require(isinstance(out,tuple) and len(out)==3,'forward tuple')
        state = model.state_dict()
        require(state.keys()==frozen.state_dict().keys(),'state keys')
        for k,v in frozen.state_dict().items():
            require(v.dtype==state[k].dtype and torch.equal(v,state[k]),'state '+k)
        for name,m in frozen.named_modules():
            if name:
                actual = model.get_submodule(name)
                require(type(m)==type(actual) and actual is layers[name] and not actual.training,'layer '+name)
        values = dict(zip('tao',out))
        for key,pair in trace.items():
            for idx,val in enumerate(pair):
                values[key+str(idx)] = val
        for key,v in values.items():
            require(isinstance(v,torch.Tensor) and v.dtype==torch.float32 and v.device.type=='cpu',key)
        buf = io.BytesIO()
        np.savez(buf,x=x,g=g,z=z,**{k:v.detach().numpy() for k,v in values.items()})
        trace.clear()
    sys.stdout.buffer.write(struct.pack('<I',buf.tell())+buf.getvalue())
    sys.stdout.buffer.flush()
