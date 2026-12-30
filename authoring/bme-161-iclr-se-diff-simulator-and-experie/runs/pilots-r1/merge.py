import json, pathlib
def load(name):
    return json.loads((pathlib.Path('runs/r1/final' if name.endswith('1') else 'runs/pilots-r1')/name/'results.json').read_text())
for a,b in [('dev1','extra12'),('fresh1','fresh12')]:
    s,t=load(a),load(b)
    print(a)
    for k,row in s['regime_metrics'].items():
        print(k,[round((v*36+t['regime_metrics'][k][col]*12)/48,5) for col,v in row.items()])
