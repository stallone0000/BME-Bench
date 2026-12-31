from pathlib import Path
import ast,hashlib,json,re
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
results=a/'results/r1'
def get(label):
 return json.loads((results/f'{label}.json').read_text())
def checks(label):
 return {c['name']:c for c in get(label)['cases']}
def quality(label):
 return [c for c in checks(label).values() if 'metrics' in c['details']]
keys=['W','H','L','T','R0','R48']
def wall(label):
 return int(re.search(r'wall (\d+)',(results/f'{label}.log').read_text())[1])
def reward(label):
 return float((results/f'{label}.reward').read_text())
def failures(label):
 return [c['name'] for c in quality(label)[1:] if not c['passed']]
def limits():
 s=(t/'environment/CONTRACT.md').read_text()
 public=[dict(zip(keys,map(float,line.split('|')[2:-1]))) for line in s.splitlines() if line.startswith('| ') and not line.startswith('| Scope')]
 grade=ast.parse((t/'tests/grade.py').read_text())
 constants={n.targets[0].id:ast.literal_eval(n.value) for n in grade.body if isinstance(n,ast.Assign) and n.targets[0].id in ('POOLED_LIMITS','REGIME_LIMITS')}
 assert len(public)==7 and public==[constants['POOLED_LIMITS']]+constants['REGIME_LIMITS']
 return public
def pct(label):
 return [v for c in quality(label) for v in c['details']['headroom_pct'].values()]
def packet(label):
 return quality(label)[0]['details']['packet_sha256']
def check(label):
 q=quality(label)
 assert [r['details']['limits'] for r in q]==limits()
 print(label,wall(label),reward(label),min(pct(label)),max(pct(label)),failures(label))
def check_oracle(label):
 check(label)
 assert len(pct(label))==42
 assert 15<=min(pct(label))<=max(pct(label))<=24
 assert get(label)['counts']=={'total':26,'pass':26,'fail':0} and reward(label)==1
 assert wall(label)<=150
 assert get(label)["elapsed_sec"]<=120
if __name__=='__main__':
 import sys
 for label in sys.argv[1:]:check(label)
