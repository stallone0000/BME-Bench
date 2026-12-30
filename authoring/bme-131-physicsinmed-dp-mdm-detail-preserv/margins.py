from limits import *
from summarize import load
import sys
for name in sys.argv[1:]:
 data=load(name)[1]
 if not data: continue
 for i,cs in enumerate(limits()[1:]):
  vs=[(max(r[n] for r in data) if i else sum(r[n] for r in data)/len(data)) for n in limits()[0]]
  print(name,[round(v*1000,4) for v in vs])
  print([round(100*(1-v/c),2) for v,c in zip(vs,cs)])
