import ast,json,re,sys
from pathlib import Path
here=Path(__file__).resolve().parent
task=Path('tasks')/here.parent.name
def assignment(file,key):
    for node in ast.parse((task/'tests'/file).read_text()).body:
        if isinstance(node,ast.Assign) and getattr(node.targets[0],'id',None)==key:
            return ast.literal_eval(node.value.args[0] if isinstance(node.value,ast.Call) else node.value)
    raise KeyError(key)
limits = assignment('acquire.py','LIMIT')
axes = assignment('grade.py','names')
assert list(map(list,zip(*limits)))==[list(map(float,line.split('|')[2:5])) for line in (task/'environment/CONTRACT.md').read_text().split('Each patient maximum')[-1].splitlines() if line.startswith('| ')]

def read(name):
    j=json.loads((here/f'{name}.json').read_text())
    log=(here/f'{name}.log').read_text()
    j['elapsed']=int(re.search(r'elapsed_ms=(\d+)',log)[1])/1000
    j['reward']=float(re.search(r'reward=(\d\.\d+)',log)[1])
    return j

def maxima(j):
    cases=j['cases']
    pooled = [c['value'] for c in cases if c['name'].startswith('pooled/')]
    def high(label):
        return [max(c['metrics'][a] for c in cases if label in c['name']) for a in axes]
    return [pooled,high('/mean'),high('/sequence')]

def headroom(j):
    return [[100*(1-v/b) for v,b in zip(vals,caps)] for vals,caps in zip(maxima(j),limits)]
if __name__=='__main__':
    for name in sys.argv[1:]:
        j=read(name)
        print(name, j['counts'], j['elapsed'],j['worker_sec'])
        for row in headroom(j):
            print(' '.join(f'{v:.3f}%' for v in row))
