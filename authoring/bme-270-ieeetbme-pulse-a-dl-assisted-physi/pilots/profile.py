import sys
sys.path[:0]=['/workspace','/tests']
from cases import cases,DEV
from engine import reconstruct
import cProfile
def run():
    for i,(_,inputs,_,_) in enumerate(cases(DEV)):
        reconstruct(*inputs)
        if i==3:break
cProfile.run('run()','/tmp/prof')
import pstats
pstats.Stats('/tmp/prof').sort_stats('cumtime').print_stats(26)
