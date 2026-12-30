from pathlib import Path
import json, re, statistics as st, hashlib, ast
t=Path('../../tasks')/Path.cwd().name
def get(name):
    b=Path(name+'.log').read_text()
    return json.loads(b.split('scores ')[1].splitlines()[0])
def read(x):
    return ast.literal_eval(re.search(x+r' = np.array\((.+)\)',(t/'tests/check.py').read_text())[1])
mean,limit=read('MEAN'),read('LIMIT')
def values(data,fn):
    return list(map(fn,zip(*data)))
def head(data,lim):
    return [100*(1-x/y) for x,y in zip(data,lim)]
def failures(row,cap):
    return [k for k,x,y in zip(names,row,cap) if x>y]
names=['lineage','active','resting','ambient','reconstruction','boundary']
if __name__=='__main__':
    for name in ['dev1','stress1','strong_competent_baseline']:
        data=get(name)
        print(name)
        for fn,cap in [(st.mean,mean),(max,limit)]:
            print([round(x,6) for x in values(data,fn)], [round(x,2) for x in head(values(data,fn),cap)])
        print([failures(row,limit) for row in data])
