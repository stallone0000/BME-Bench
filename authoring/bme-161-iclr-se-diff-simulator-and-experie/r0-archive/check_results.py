from pathlib import Path
import ast,json
base=Path(__file__).resolve().parent
t=base.parent.parent/'tasks'/base.name
def thresholds():
    tree=ast.parse((t/'tests/grade.py').read_text())
    return [ast.literal_eval(stmt.value.args[0]) for stmt in tree.body if isinstance(stmt,ast.Assign) and stmt.targets[0].id in ['POOL','PEAK']]
def results(name):
    rows=(base/'runs'/(name+'.log')).read_text().splitlines()
    report=next((json.loads(l) for l in rows if l.startswith('{')), {})
    for key in ['elapsed_ns','peak_bytes','reward']:
        report[key]=float(next((l.split()[1] for l in rows if l.startswith(key+' ')), 'nan'))
    return report
def margins(row,limit):
    return [100*(1-x/y) for x,y in zip(row,limit)]
def failures(r,limit):
    return [[n for n,x,y in zip(r['axes'],row,limit) if x>y] for row in r['regimes']]
if __name__=='__main__':
    pool,peak=thresholds()
    for log in sorted((base/'runs').glob('*.log')):
        r=results(log.stem)
        if 'pool' not in r: continue
        print(log.stem,r['elapsed_ns']/1e9,r['reward'])
        for k,cap in [('pool',pool),('worst',peak)]:
            print(k,' '.join('%.6g'%x for x in r[k]),'margins',' '.join('%.2f'%x for x in margins(r[k],cap)))
        print([len(f) for f in failures(r,peak)])
