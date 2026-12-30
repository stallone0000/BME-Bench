import sys, io, inspect
import numpy as np
sys.path.insert(0,'/workspace')
from train_utils.data_loader import FusionDataset
from train_utils.model_handler import FusionGenerator
for cls,name,file in [(FusionDataset,'demix','data_loader'),(FusionGenerator,'condition','model_handler')]:
    assert isinstance(vars(cls)[name],staticmethod)
    assert inspect.getfile(cls)=='/workspace/train_utils/'+file+'.py'
for _ in range(61):
    length=int.from_bytes(sys.stdin.buffer.read(4),'little')
    with np.load(io.BytesIO(sys.stdin.buffer.read(length)),allow_pickle=False) as packet:
        record=dict(packet)
    # One fixed-size frame per attempt, including a failed replay.
    stage='demix'
    try:
        measurements=FusionDataset.demix(record)
        stage='condition'
        result=FusionGenerator.condition(measurements)
        stage='conversion'
        e,r,d=result
        out=[]
        for a,n in zip((e,r,d),(960,960,5)):
            a=np.asarray(a)
            if a.shape!=(n,) or np.iscomplexobj(a):
                raise ValueError('invalid sensor vector')
            out.append(np.asarray(a,dtype='<f8').tobytes())
        frame=bytes(64)+b''.join(out)
    except Exception as exc:
        error=f'{stage}: {type(exc).__name__}'.encode('ascii','replace')
        frame=error[:64].ljust(64,b'\0')+bytes(1925*8)
    sys.stdout.buffer.write(frame)
    sys.stdout.buffer.flush()
