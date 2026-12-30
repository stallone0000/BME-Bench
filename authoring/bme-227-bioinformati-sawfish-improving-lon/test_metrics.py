import sys, tomllib, pathlib, json, math
t=pathlib.Path('../../tasks')/pathlib.Path.cwd().name
sys.path.insert(0,str(t/'tests'))
from suite import score
from grade import LIMITS,POOL
doc=(t/'environment/CONTRACT.md').read_text()
rows=[list(map(float,r.split('|')[2:-1])) for r in doc.splitlines() if r.startswith('| ') and 'GErr' not in r]
assert rows==[POOL]+LIMITS
assert tomllib.loads((t/'task.toml').read_text())['environment']['gpus']==0
A=(0,1,0)
B=(1,0,1)
truth=[(A,B),(B,A),(B,A),(A,B)]
def line(p):
    return ' '.join(p+['1','1']+['0','1','0']*12+['0','1','0']*4)
row=line(['010','101','101','010'])
assert score(row,truth)==[0,0,0,0,12,12,24,12]
assert score(line(['101','010','010','101']),truth)[:4]==[0]*4
assert score(line(['011','100','100','011']),truth)[:4]==[0,0,8,0]
for j,bad in [(0,'20'),(3,'01'),(4,'2'),(5,'-1'),(6,'nan'),(8,'0.8'),(-1,'inf'),(-1,'-0.1'),(-1,'0.9 0.1')]:
    tokens=row.split()
    tokens[j]=bad
    try: score(' '.join(tokens),truth)
    except (AssertionError,ValueError): pass
    else: raise AssertionError(j)
print('Metrics, swap invariance, non-global phase penalty, invalid paths, probability and contract checks passed')
