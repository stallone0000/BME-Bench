import sys, inspect, json, numpy as np
sys.path[:0]=['/workspace','/tests']
import grade,suite_gen
from core.models import reduce
from core.models.model import ScoreModel
lib=grade.load_dp_lib('/tmp/reference.so')
_,items,_=suite_gen.generate_full_suite(912601,80)
base=inspect.getsource(reduce.features)
variants=dict(joint=reduce.features)
for axis,src in zip('XYBRF',['100.)','64*65.', 'bw=65.','80.)','ev*(80.']):
    # Large finite preference, leave all other costs in place.
    variant=base.replace(src,src.replace('100.', '10000.').replace('65.', '6500.').replace('80.', '8000.'))
    namespace=vars(reduce).copy()
    exec(variant,namespace)
    variants[axis]=namespace['features']
model=ScoreModel()
scores={v:[] for v in variants}
for _,_,scan,(o,q) in items:
    ref=grade.compute_exact_reference(lib,dict(scan,obs=o,simplex=q))
    for v,fn in variants.items():
        reduce.features=fn
        out=model.reconstruct(scan)
        out['npy_bytes']=sum(a.nbytes+128 for a in out.values())
        ok,reason,info=grade.verify_case_hard_and_score(scan,out,*ref)
        assert ok,reason
        scores[v].append([info[k] for k in 'XYBRF'])
print(json.dumps({v:dict(zip('XYBRF',np.mean(s,axis=0))) for v,s in scores.items()},indent=2))
