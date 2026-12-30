import sys
from pathlib import Path
sys.path.insert(0,'/workspace')
from engine import load,run
import numpy as np

folder = Path(sys.argv[1])
model, clock = load()
calls = set()


def observe(obj, name):
    fn = getattr(obj,name)
    def wrapped(*a,**kw):
        calls.add(name)
        return fn(*a,**kw)
    setattr(obj,name,wrapped)


observe(model.encoder,'forward')
observe(clock,'ddim_reverse_sample')
observe(clock,'ddim_sample')
for f in sorted(folder.glob('in*.npz')):
    calls.clear()
    with np.load(f) as data:
        result = run(model, clock, dict(data))
    if len(calls)!=3:
        raise ValueError('missing model calls')
    np.savez(folder/('out'+f.name[2:]),*result)
