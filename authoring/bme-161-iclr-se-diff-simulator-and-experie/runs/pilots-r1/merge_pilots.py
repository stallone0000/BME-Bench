import json, pathlib
def load(name):
    return json.loads((pathlib.Path('runs/r1')/name/'results.json').read_text())
for a,b in [('dev1','extraDev'),('fresh1','freshExtra')]:
    s,t=load(a),load(b)
    print(a)
    for k,row in s['regime_metrics'].items():
        print(k,[round((v*22+t['regime_metrics'][k][col]*14)/36,5) for col,v in row.items()])
