import json, ast
from pathlib import Path
d = Path(__file__).resolve().parent
a = d.parent
task = a.parents[1]/'tasks'/a.name
const = {n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse((task/'tests/phantom.py').read_text()).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id.endswith("_CEILINGS")}
pool=const['POOLED_CEILINGS']
worst=const['REGIME_CEILINGS']
def read(name):
    return json.loads((d/(name+'.json')).read_text())
def values(r):
    m=r['metrics']
    for k,v in pool.items():
        yield 'pooled_'+k, v, m['pooled'][k], 'all'
    for k,v in worst.items():
        x,reg=max((s[k],reg) for reg,s in m['regimes'].items())
        yield 'worst_'+k, v, x, reg[:3]
def margin(r):
    return {k:100*(1-x/c) for k,c,x,_ in values(r)}
def failed(r):
    return [c for c in r['cases'] if c['id'].startswith('R') and not c['passed']]
controls='r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop'.split()
refs='dev1 dev2 unseen1 unseen2'.split()
if __name__=='__main__':
    for n in refs+controls:
        try: r=read(n)
        except (FileNotFoundError,ValueError): continue
        print(n,r['reward'],r['elapsed_sec'],r['counts'],len(failed(r)))
        if r['metrics']['pooled']:
            print('values',*[round(x,6) for _,_,x,_ in values(r)])
            print('margin',*[round(x,3) for x in margin(r).values()])
