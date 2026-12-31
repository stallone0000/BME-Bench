from pathlib import Path
import ast, json, hashlib
import numpy as np
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
src=(t/'tests/grade.py').read_text()
lim,cap = [np.array(ast.literal_eval(src.split(k+' = np.array(')[1].split(')')[0])) for k in ['LIMIT','CAP']]
def load(name):
    lines=(a/'results'/(name+'.log')).read_text().splitlines()
    rows = np.array([ast.literal_eval(s.split(' ',1)[1]) for s in lines if s[:1].isdigit() and ' [' in s])
    pooled = np.array(ast.literal_eval(next(s for s in lines if s.startswith('pooled')).split(' breaches')[0][7:]))
    assert rows.shape==(12,5)
    timing = float(next(s for s in lines if s.startswith('seconds')).split()[1])
    mem=int(next(s for s in lines if s.startswith('peak bytes')).split()[-1])
    return pooled, rows, timing, mem, lines[-1]
if __name__=='__main__':
    for f in sorted((a/'results').glob('*.log')):
        if 'pooled' not in f.read_text(): continue
        p,x,sec,mem,reward=load(f.stem)
        print(f.name,sec,mem,reward,'multi',((x>cap).sum(1)>=2).sum())
        print('pooled',p,'room',np.round(100*(1-p/lim),2))
        print('worst',x.max(0),'room',np.round(100*(1-x.max(0)/cap),2))
