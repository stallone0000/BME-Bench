import sys,json,ast
from pathlib import Path
d=Path(__file__).parent
t=Path('tasks')/d.name
limits=[ast.literal_eval(line.split('np.array(')[1][:-1]) for line in (t/'tests/grade.py').read_text().splitlines() if '= np.array(' in line and line[0].isupper()]
def read(name):
    return next((json.loads(line) for line in (d/(name+'.log')).read_text().splitlines() if line.startswith('{')),None)
def margins(rec):
    return [[round(100*(1-v/c),3) for v,c in zip(rec[k],lim)] for k,lim in zip(('pooled','worst'),limits)]
if __name__=='__main__':
    for name in sys.argv[1:]:
        rec=read(name)
        if rec:
            print(name,rec['reward'],margins(rec))
            print(sum(sum(r>c for r,c in zip(row,limits[1]))>=2 for row in rec['regimes']))
