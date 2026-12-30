import sys,time
sys.path[:0]=['/workspace','/tests']
import engine
from phantoms import *
from score import evaluate
start=time.monotonic()
for i in range(12):
    for j in range(3):
        raw,truth=case(i,j)
        q=engine.estimate(raw)
        m,z=evaluate(raw,truth,engine.replay(raw,q))
        print(i,j,*(round(float(a),5) for a in m+z), round(time.monotonic()-start,3),flush=True)
