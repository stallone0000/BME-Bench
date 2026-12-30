import sys,json
from pathlib import Path
def load(p):return json.loads(Path(p).read_text())['cases']
def vals(c):
    return [round(v,4) for v in c.values() if type(v)==float]+[round(v,4) for v in c.get('actuator_ratios',[])]
for f in sys.argv[1:]:
    print(f)
    for c in load(f):
        print(c['name'],c['pass'],*vals(c),c.get('error',''))
