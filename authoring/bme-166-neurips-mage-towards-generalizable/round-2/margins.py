from pathlib import Path
import json, sys
v=Path(__file__).resolve().parent
task=v.parents[2]/'tasks'/v.parent.name
def contract():
    lines=(task/'environment/CONTRACT.md').read_text().split('| Scope |')[-1].splitlines()[2:8]
    return [[float(x) for x in l.split('|')[2:-1]] for l in lines]
def table(s):
    return [list(d.values()) for d in [*s['per_recording_ppm'].values(), s['pooled_ppm'],s['worst_period_ppm']]]
def margins(s):
    return [[100*(1-x/y) for x,y in zip(row,caps)] for row,caps in zip(table(s),contract())]
def get(name):
    return json.loads((v/name/'results.json').read_text())
if __name__=='__main__':
    for arg in sys.argv[1:]:
        d=get(arg)
        s=d['summary']
        print(arg,d['counts'],s['total_elapsed_sec'])
        for row,hr in zip(table(s),margins(s)):
            print(' '.join('%7.2f'%x for x in row),' | ',' '.join('%6.2f'%x for x in hr))
