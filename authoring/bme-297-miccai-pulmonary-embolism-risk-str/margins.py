from compare import readlog
import sys
from pathlib import Path
from ast import literal_eval
grade = Path(__file__).resolve().parents[2]/'tasks'/Path(__file__).resolve().parent.name/'tests/grade.py'
cap=literal_eval(next(x for x in grade.read_text().splitlines() if x.startswith("LIMITS = ")).split('np.array(')[-1][:-1])
def head(x,c):
    return [100*(1-a/b) for a,b in zip(x,c)]
if __name__ == '__main__':
    for name in sys.argv[1:]:
        rows=readlog(name)
        print(name)
        margins=[head(*x) for x in zip(rows,cap)]
        for i,m in enumerate(margins):
            print(i+1,*('%6.1f'%v for v in m))
        print('worst',*('%6.1f'%min(v) for v in zip(*margins[:-1])))
