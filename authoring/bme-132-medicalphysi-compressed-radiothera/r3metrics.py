from pathlib import Path
import ast,json,sys
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
limits=ast.literal_eval(ast.parse((t/'tests/score.py').read_text()).body[2].value)
def metrics(d):
    return {k:(d['pooled'][k], max(c['metrics'][k] for c in d['cases'])) for k in limits}
def margins(d):
    return [100*(1-x/y) for k,vs in metrics(d).items() for x,y in zip(vs,limits[k])]
if __name__=='__main__':
    for n in sys.argv[1:]:
        p=a/f'r3/{n}.json'
        if p.stat().st_size:
            d=json.loads(p.read_text())
            print(n, d['counts'], ' '.join('%.2f'%x for x in margins(d)))
