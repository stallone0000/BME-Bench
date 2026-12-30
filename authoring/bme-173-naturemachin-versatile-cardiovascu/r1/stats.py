from pathlib import Path
import ast
t=Path('../../tasks')/Path.cwd().name
caps=ast.literal_eval((t/'tests/limits.py').read_text().split('=',1)[1])
axes='Lead Target Energy Charge Joint Forecast'.split()
routes=[s.split('|')[1].strip() for s in open('table')]
def read(n):
    return [list(map(float,s.split()[2:8] if s.startswith('case ') else s.split()[1:])) for s in open('logs/'+n+'.log') if s.startswith(('case ','pooled '))]
def margins(n):
    return [[100*(1-x/y) for x,y in zip(row,cap)] for row,cap in zip(read(n),caps)]
if __name__=='__main__':
    import sys
    for n in sys.argv[1:]:
        print(n)
        for route,vals in zip(routes,margins(n)):
            print(route,*[round(x,2) for x in vals],','.join(k for k,x in zip(axes,vals) if x<0))
