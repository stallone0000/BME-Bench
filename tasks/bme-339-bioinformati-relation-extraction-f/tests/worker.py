import sys, pickle
sys.path.insert(0,'/workspace')
import numpy as np
import pandas as pd
import pipeline
from contextlib import redirect_stdout

while True:
    try:
        frame = pickle.load(sys.stdin.buffer)
    except EOFError:
        break
    ix = frame.index.copy()
    with redirect_stdout(sys.stderr):
        out = pipeline.postprocess_relations(frame)
    assert isinstance(out,pd.DataFrame) and ix.equals(out.index)
    pred = out['processed_relation'].to_numpy()
    assert pred.ndim==1 and pred.dtype.kind in 'iu' and pred.min()>=0 and pred.max()<10
    sys.stdout.buffer.write(pred.astype('u1').tobytes())
    sys.stdout.buffer.flush()
