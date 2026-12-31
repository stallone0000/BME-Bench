from pathlib import Path
import json,re
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
v=(t/'tests/verify.py').read_text()
import ast
cap=[ast.literal_eval(re.search(x+' = np.array\\((.*)\\)',v).group(1)) for x in ('LIMIT','WORST')]
def record(f):
 return next((json.loads(s) for s in f.read_text().splitlines() if s.startswith('{')),None)
def show():
 for f in sorted((a/'runs').glob('*.log')):
    r=record(f)
    if not r:
        print(f.stem,'incomplete or replay failed',len(f.read_text().splitlines()))
        continue
    print(f.stem,r['passed'],r['bad'])
    for name,L in zip(('pooled','worst'),cap):
        print(name, ' '.join('%.5g'%z for z in r[name]),' margins ',' '.join('%.2f'%(100-100*z/l) for z,l in zip(r[name],L)))
if __name__=='__main__':show()
