import sys,time,resource,json
sys.path[:0]=['/workspace','/tests']
import panel
from generate import chromosome
from score import contribution,losses
start=time.monotonic()
for i in range(int(sys.argv[1]),864,2):
    p,y,e=chromosome(*divmod(i,216))
    stat=contribution(p,y,e,*panel.run(p))
    print(json.dumps([i,stat.tolist(),time.monotonic()-start,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss]),flush=True)
