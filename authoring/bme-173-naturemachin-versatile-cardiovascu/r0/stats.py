import sys
from pathlib import Path
sys.path.insert(0,str(Path('../../tasks')/Path.cwd().name/'tests'))
from limits import POOL,CAPS
def read(log):
    return [[float(x) for x in s.split()[-5:]] for s in open(log) if s.startswith(('case','pooled'))]
def margin(log):
    return [[100*(1-v/c) for v,c in zip(row,caps)] for row,caps in zip(read(log),CAPS+[POOL])]
if __name__=='__main__':
    for log in sys.argv[1:]:
        m=margin(log)
        print(log,len(m))
        for i,row in enumerate(m):
            print(i,*['%.2f'%v for v in row])
