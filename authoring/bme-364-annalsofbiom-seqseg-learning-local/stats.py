import sys,re,ast
from pathlib import Path
profiles=ast.literal_eval(Path('../../tasks/'+Path.cwd().name+'/tests/phantom.py').read_text().split('profiles = ')[1].split('def make')[0].strip())
for name in sys.argv[1:]:
 print(name)
 data=[]
 for i,(line,pr) in enumerate(zip(open(name),profiles)):
    values = list(map(float,line.split('[')[1].split(']')[0].split()))
    d = (pr[1]/.93)**1.5*(pr[2]/.105)
    a=[round(v/d,5) for v in values]
    data.append(a)
    print(i,round(d,3),*a)
 print('max',*map(max,zip(*data)))
