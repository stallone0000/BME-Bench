import sys
import io
import struct
import numpy as np
import torch
sys.path.insert(0,'/workspace')
import blocks
import alignment
import decoder

torch.set_num_threads(1)
torch.manual_seed(52)
model = decoder.Monitor().load_calibration('/workspace/calibration.bin')
assert isinstance(model,blocks.Backbone)
names = 'embedding channel_embedding temporal_transformer spatial_transformer spatial_attn_pool classifier'.split()
calls = []
layers = [getattr(model,n) for n in names]
for name, layer in zip(names,layers):
    layer.register_forward_hook(lambda m,i,o,key=name: calls.append(key))
state = {k:v.clone() for k,v in model.state_dict().items()}
expected = blocks.Backbone().load_calibration("/workspace/calibration.bin")
assert all(k in state and torch.equal(state[k],v) for k,v in expected.state_dict().items())
assert all(type(getattr(expected,n)) is type(getattr(model,n)) for n in names)
original = alignment.EA_online
def trace(x,R,sample_num):
    assert sample_num == j
    assert np.allclose(R, previous,rtol=1e-10,atol=1e-8)
    updates.append(np.array(x,copy=True))
    r = original(x,R,sample_num)
    calls.append('EA')
    refs.append(r.copy())
    return r
alignment.EA_online = trace
previous = np.zeros((20,20))
for j in range(6):
    size = struct.unpack('<I',sys.stdin.buffer.read(4))[0]
    with np.load(io.BytesIO(sys.stdin.buffer.read(size)),allow_pickle=False) as data:
        packet = dict(data)
    calls.clear()
    refs = []
    updates = []
    if not j:
        stream = alignment.Stream()
    result = stream.step(packet)
    assert isinstance(result,tuple) and len(result)==3
    for q in result:
        assert isinstance(q,np.ndarray) and q.shape==(20,1024) and q.dtype==np.float64
    assert calls==['EA'] and np.array_equal(updates[0],result[0])
    previous = refs[0]
    z = torch.tensor(np.ascontiguousarray(result[2]),dtype=torch.float32)[None,None]
    with torch.inference_mode():
        out = model(z)
    assert isinstance(out,tuple) and len(out)==3
    assert sorted(calls)==sorted(names+['EA'])
    assert all(getattr(model,n) is l for n,l in zip(names,layers))
    assert all(not m.training for m in model.modules())
    assert all(torch.equal(state[k],v) for k,v in model.state_dict().items())
    for q,shape in zip(out,[(1,8,40),(1,20),(1,2)]):
        assert isinstance(q,torch.Tensor) and q.dtype==torch.float32 and q.device.type=='cpu' and tuple(q.shape)==shape
    for q in (*result,refs[0],*out):
        sys.stdout.buffer.write(np.asarray(q,dtype='<f8').tobytes())
    sys.stdout.buffer.flush()
