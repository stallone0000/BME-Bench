"""Check equivalence of the independent-update control without instrumentation."""
import numpy as np
from pathlib import Path
import sys,types
a=Path(__file__).resolve().parent
d=a.parents[1]/'tasks'/a.name
sys.path.insert(0,str(d/'tests'))
from phantom import build_cohort
batch,_=build_cohort(88437,per=2)
def run(p):
    column=types.ModuleType('column')
    sys.modules['column']=column
    exec((d/'environment/column.py').read_text().split('def identify(')[0]+(p/'inverse.py').read_text(),column.__dict__)
    network=types.ModuleType('network')
    exec((d/'environment/network.py').read_text().split('def replay(')[0]+(p/'connect.py').read_text(),network.__dict__)
    theta=column.identify(batch)
    return theta,network.replay(batch,theta)
base=run(d/'solution')
ctrl=run(a/'a-controls/standalone_bypass')
for label,x,y in zip(['fields','replay'],base,ctrl):
    print(label,x.shape,np.max(abs(x-y)))
    np.testing.assert_array_equal(x,y)
