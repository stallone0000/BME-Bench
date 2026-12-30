# Diagnostic only, no deadlines or reward. Serialized inputs reproduce private copies.
import time,json,pickle
from engine import factors as fw
from engine.optimization import Optimization
from courses import course
source=open("/tests/score.py").read()
guard="raise ValueError('fluence bounds')"
assert source.count(guard)==1
log="""bad.add(f"step {t} min {x.min()} max {x.max()} cap {c['cap']}")"""
exec(source.replace(guard,log))
fw.Optimization=Optimization
def clone(args):
    return pickle.loads(pickle.dumps(args,protocol=5))
def calibrate(args,shapes):
    return fw.calibrate(*clone(args))
def plan(args,shapes):
    c,S,H,W=clone(args)
    return [Optimization(c).plan(S,H,W)]
for i in [8,9,10,11,0,1,2,3,4,5,6,7]:
    start=time.monotonic()
    vals,bad=assess(*course(*divmod(i,2)),calibrate,plan,fw)
    print(json.dumps([i,vals,bad,time.monotonic()-start]))
