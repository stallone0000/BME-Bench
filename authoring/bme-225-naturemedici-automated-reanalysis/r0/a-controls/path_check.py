from collections import Counter
import sys
sys.path[:0]=['/workspace','/tests']
from workloads import COHORT_SPECS, generate_block
from numpy.random import default_rng
from pipeline import run
counts=Counter()
def trace(f,event,arg):
    if event=='call' and f.f_code.co_filename in ('/workspace/utils.py','/workspace/run_small_filtering.py'):
        counts[f.f_code.co_name]+=1
rng=default_rng(1123)
blocks=[generate_block(rng,p,i)[0] for i,p in enumerate(COHORT_SPECS)]
sys.setprofile(trace)
for c in blocks: run(c)
sys.setprofile(None)
for k,v in sorted(counts.items()):
    if not k.startswith('<'): print(k,v)
