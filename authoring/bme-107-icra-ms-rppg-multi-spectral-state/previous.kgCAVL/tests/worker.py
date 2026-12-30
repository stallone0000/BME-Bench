import sys,io,struct
import numpy as np
sys.path.append('/workspace')
import reader,loader

def send(a,shape,low,high):
    assert isinstance(a,np.ndarray) and a.shape==shape and a.dtype.kind=='f'
    assert np.isfinite(a).all() and a.min()>=low and a.max()<=high
    a=np.array(a,dtype=float)
    sys.stdout.buffer.write(a.tobytes())
    sys.stdout.buffer.flush()
    return a

model=reader.calibrated()
state={k:v.clone() for k,v in model.state_dict().items()}
src=sys.stdin.buffer
while size:=src.read(4):
    with np.load(io.BytesIO(src.read(struct.unpack('<I',size)[0]))) as data:
        sample=dict(data)
        p=loader.restore(sample)
        assert sample.keys()==set(data.files)
        for key,v in sample.items():
            assert v.dtype==data[key].dtype and np.array_equal(v,data[key])
    p=send(p,(160,4),-3,3)
    h=np.frombuffer(src.read(1280),float).copy()
    before=p.copy(),h.copy()
    r=model.rate(p,h)
    assert np.array_equal(before[0],p) and np.array_equal(before[1],h)
    assert all(not m.training for m in model.modules())
    assert state.keys()==model.state_dict().keys()
    assert all(v.equal(state[k]) for k,v in model.state_dict().items())
    send(r,(120,),40,200)
