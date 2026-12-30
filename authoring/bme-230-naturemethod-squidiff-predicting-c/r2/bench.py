import sys,time,resource
sys.path[:0]=['/workspace','/tests']
import engine, regimes
m,c=engine.load()
for name,b,x in regimes.build_edge_batches(m,c)+regimes.build_scored_batches(m,c):
    t=time.monotonic()
    p,h=c.resolve(x,b)
    print(name,time.monotonic()-t,resource.getrusage(0).ru_maxrss/1024,b['balance'],p[:,:b['cut'][0]+1,...,1].sum(), flush=True)
