import sys,ast,re
from pathlib import Path
s=(Path(__file__).parents[2]/'tasks'/Path(__file__).parent.name/'tests/evaluate.py').read_text()
def limits(name):
    return ast.literal_eval(re.search(name+r' = np.array\((.*)\)',s)[1])
def read(log):
    log=(Path(__file__).parent/'logs'/log).read_text()
    rows=[list(map(float,l.split()[1:7])) for l in log.splitlines() if l.split() and l.split()[0].isdigit()]
    pooled=list(map(float,re.search(r'pool (0\..*)',log)[1].split()))
    return rows,pooled,list(map(float,re.search(r"worst (0\..*)",log)[1].split()))
if __name__=='__main__':
    for arg in sys.argv[1:]:
        print(arg)
        r,p,m=read(arg)
        for name,values in [('cap',p),('worst',m)]:
            print(name, [round(x,6) for x in values])
            print('margin',[round(100*(1-x/y),2) for x,y in zip(values,limits(name))])
