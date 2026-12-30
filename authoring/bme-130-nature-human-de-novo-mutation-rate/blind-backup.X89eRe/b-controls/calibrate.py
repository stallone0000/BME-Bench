from cohort import *
from metrics import *
import panel,reference
import sys
panel.consistency.measure=reference.measure
panel.inheritance.infer=lambda p,L:reference.infer(p,L,len(sys.argv)>1)
def show(name,x):
    print(name,*(x[:,0]/x[:,1]).round(6),flush=True)
total=0
for name in REGIMES:
    acc=0
    for j in range(6):
        p,y=sample(name,j)
        acc+=tally(p,y,panel.run(p))
    show(name,acc)
    total+=acc
show('all',total)
