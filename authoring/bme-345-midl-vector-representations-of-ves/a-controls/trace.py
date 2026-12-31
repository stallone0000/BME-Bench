import sys
sys.path[:0]=['/workspace','/tests']
import core, phantom, pipeline, numpy as np
from collections import Counter
calls=Counter()
def trace(frame,event,arg):
    if event=='call' and frame.f_code.co_filename.startswith('/workspace/'):
        calls[frame.f_code.co_name]+=1

sys.setprofile(trace)
scan,p,c=phantom.phantom(np.random.default_rng([345,0,0]),0)
m,x=pipeline.reconstruct(scan)
sys.setprofile(None)
print('edges',len(c),'incidence',int(m.sum()))
print(calls)
for key in ('decode_clusters','restore','add_octaves','get_node','count_edges','select_incomplete_node_idx','make_parents_single','make_branches_single'):
    assert calls[key]
