from strong import *
from fields import generate
from metrics import evaluate
from engine.factors import split
for i in range(12):
    c,A=generate(i)
    S,H,W=split(A,c['threshold_perc'],c['rank'])
    x=solve(c,A)
    print(i, np.round(list(evaluate(c,A,S,H,W,x,S@x+H@(W@x))[0].values()),6), evaluate(c,A,S,H,W,x,S@x+H@(W@x))[1],flush=True)
