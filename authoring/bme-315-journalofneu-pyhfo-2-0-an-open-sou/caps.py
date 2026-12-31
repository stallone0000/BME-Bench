from summarize import *
t=Path('../../tasks')/Path.cwd().name
code=Path('repair/a-suite/grade.py').read_text()
import ast
caps=[ast.literal_eval(code.split(c+' = np.array(')[1].split(')')[0]) for c in ('POOL','STANDARD','STRESS')]+[[float(code.split('BALANCED = ')[1].splitlines()[0])]]
def head(x,c):
    return 100*(1-x/c)
if __name__=='__main__':
    for name in sys.argv[1:]:
        d=load(name)
        print(name,d['seconds'],d['reward'])
        for m,lim in zip(metrics(d),caps):
            print(', '.join(f'{v:.4f} ({head(v,c):.1f}%)' for v,c in zip(m,lim)))
