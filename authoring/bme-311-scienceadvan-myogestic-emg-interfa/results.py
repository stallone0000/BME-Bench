from pathlib import Path
import re,ast
from collections import namedtuple

task = Path('../../tasks')/Path.cwd().name
grade = (task/'tests/grade.py').read_text()
pool,cap = [ast.literal_eval(x) for x in re.findall(r'^(?:POOL|CAP) = np.array\((\[.*?\])\)',grade,re.M)]
axes = ['hold','open','closing','release','motion']
Result = namedtuple('Result','groups pooled worst reward seconds peak')
def parse(name):
    txt = Path(name+'.log').read_text()
    rows = [[float(i) for i in x.split()] for x in re.findall(r'\[([\d. e+-]+)\]',txt)]
    assert len(rows)==14
    return Result(rows[:-2],rows[-2],rows[-1],*[float(re.search('^'+s+' (.*)$',txt,re.M)[1]) for s in ['reward','seconds','peak']])
def fail(arr,limits):
    return [a for a,x,y in zip(axes,arr,limits) if x>y]
def head(arr,limits):
    return [round((1-x/y)*100,2) for x,y in zip(arr,limits)]
if __name__=='__main__':
    import sys
    for name in sys.argv[1:]:
        r=parse(name)
        print(name,r.reward,r.seconds,r.peak)
        print('pooled',r.pooled,head(r.pooled,pool))
        print('worst',r.worst,head(r.worst,cap))
        print('multi',sum(len(fail(g,cap))>=2 for g in r.groups))
