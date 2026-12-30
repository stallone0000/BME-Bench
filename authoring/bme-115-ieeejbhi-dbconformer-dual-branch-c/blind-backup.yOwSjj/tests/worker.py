import sys,io,struct
sys.path.insert(0,'/workspace')
import torch,numpy as np
torch.set_num_threads(1)
torch.manual_seed(421)
import blocks
gold=blocks.Backbone().load_calibration('calibration.bin')
import decoder,alignment
assert issubclass(decoder.Monitor,blocks.Backbone)
model=decoder.Monitor()
blocks.Backbone.load_calibration(model,'calibration.bin')
def intact():
    mods=dict(model.named_modules())
    for k,m in gold.named_modules():
        if k: assert type(mods[k]) is type(m)
        assert not mods[k].training
    state=model.state_dict()
    for k,v in gold.state_dict().items():
        assert state[k].dtype==v.dtype and torch.equal(state[k],v)
intact()
history=[]
original=alignment.EA_online
def spy(x,R,sample_num):
    r=np.asarray(R).copy()
    out=original(x,R,sample_num)
    history.append((x.copy(),r,sample_num,out.copy()))
    return out
alignment.EA_online=spy
stream=alignment.Stream()
trace={}
def capture(name):
    def hook(module,args,kwargs,out):
        assert name not in trace
        arg=(args or tuple(kwargs.values()))[0]
        trace[name]=arg.clone()
        trace[name+'_out']=(out[1] if name=='classifier' else out).clone()
    return hook
for name in ('embedding','channel_embedding','temporal_transformer','spatial_transformer','spatial_attn_pool','classifier'):
    getattr(model,name).register_forward_hook(capture(name),with_kwargs=True)
for j in range(6):
    size,=struct.unpack('<I',sys.stdin.buffer.read(4))
    packet=dict(np.load(io.BytesIO(sys.stdin.buffer.read(size)),allow_pickle=False))
    ans=stream.step(packet)
    assert isinstance(ans,tuple) and len(ans)==3
    for v in ans: assert isinstance(v,np.ndarray) and v.dtype==np.float64 and v.shape==(20,1024) and np.isfinite(v).all()
    x,g,z=ans
    assert len(history)==1
    called,prior,count,ref=history.pop()
    assert count==j and np.array_equal(called,x)
    data=dict(x=x.copy(),g=g.copy(),z=z.copy(),prior=prior,ref=ref)
    assert not trace
    intact()
    with torch.inference_mode():
        outputs=model(torch.tensor(z.astype('f',order='C'))[None,None])
        assert isinstance(outputs,tuple) and len(outputs)==3 and len(trace)==12
        trace.update(zip('tao',outputs))
        for k,v in trace.items():
            assert isinstance(v,torch.Tensor) and v.dtype==torch.float32 and v.device.type=='cpu' and v.isfinite().all()
            data[k]=v.numpy()
        intact()
    buf=io.BytesIO()
    np.savez(buf,**data)
    sys.stdout.buffer.write(struct.pack('<I',buf.tell())+buf.getvalue())
    sys.stdout.buffer.flush()
    trace.clear()
