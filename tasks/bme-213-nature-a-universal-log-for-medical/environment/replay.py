"""Binary transport for offline replay."""
import sys
import os
import io
import numpy as np
import pandas as pd

sys.path.insert(0,os.path.dirname(__file__))
from waveforms import PPGRecording, link
from beat_overlay import detect


def replay():
    for line in sys.stdin.buffer:
        log = pd.read_json(io.BytesIO(line),orient='split',dtype=False)
        groups = np.asarray(link(log))
        if groups.shape!=(4,6) or groups.dtype.kind not in 'iu':
            raise ValueError("invalid event groups")
        sys.stdout.buffer.write(groups.astype(float).tobytes())
        sys.stdout.buffer.flush()
        for key in groups.ravel():
            data = np.frombuffer(sys.stdin.buffer.read(72000),dtype=float).reshape(3000,3)
            x = np.asarray(PPGRecording(data).recover())
            if x.shape!=(3000,) or x.dtype.kind!='f':
                raise ValueError('expected a real trace')
            x = x.astype(float,copy=True)
            x.flags.writeable = False
            p = np.asarray(detect(x))
            if p.ndim!=1 or not 4<=len(p)<=100 or p.dtype.kind not in 'iu':
                raise ValueError("invalid peaks")
            out = np.zeros(3101)
            out[:3000], out[3000], out[3001:3001+len(p)] = x,len(p),p
            sys.stdout.buffer.write(out.tobytes())
            sys.stdout.buffer.flush()


if __name__=='__main__':
    replay()
