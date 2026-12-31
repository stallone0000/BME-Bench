import sys
sys.path.insert(0,'/tests')
import grade
grade.REGIMES = grade.REGIMES[:1]
orig = grade.case
grade.case = lambda rng,i,j: orig(rng,10,j)
import subprocess as sp
p = sp.Popen([sys.executable,'-c',open('/tests/run.py').read()],stdin=sp.PIPE,stdout=sp.PIPE)
for s in (815390,412703):
    fn = grade.case
    import numpy as np
    grade.case = lambda rng,i,j: orig(np.random.default_rng([s,10,j]),10,j)
    grade.evaluate(p,s)
p.stdin.close()
p.wait()
