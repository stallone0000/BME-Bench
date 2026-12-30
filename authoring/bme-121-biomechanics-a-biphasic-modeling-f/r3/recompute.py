"""Rebuild the independent normalization from the same generator as the data."""
import json,sys,wall,make
import numpy as np
from scale import scale

def solve(c,m,P):
    try:
        return wall.sweep(c,m,[P])[-1]
    except ArithmeticError:
        return wall.sweep(c,m,np.linspace(P/8,P,8))[-1]

scales=[]
for i,(c,target,base) in enumerate(json.load(open('/out/cases.json'))):
    m=np.array(make.create(i))
    value=scale(c,m,list(map(np.array,target)),base,solve)
    print(i,value,flush=True)
    scales.append(value)
json.dump(scales,open('/out/scales.json','w'),allow_nan=False)
