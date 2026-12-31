from pathlib import Path
import json,ast,os
def scores(name):
 d=json.loads(Path('r1',name,'results.json').read_text())
 return [[x['metrics']['value'] for x in d['cases'] if x['name'].startswith('pooled')]]+[list(x['metrics'].values()) for x in d['cases'] if x['name'].startswith('R')]
def limits():
 s=Path(os.environ['t']+'/tests/evaluate.py').read_text()
 return [ast.literal_eval(s.split("dict(zip(AXES, ")[1].split("))")[0])]+ast.literal_eval(s.split("LIMITS = ")[1].split("MAX_RSS_KIB")[0].strip())
def headroom(values,lim):
 return [[100*(1-x/y) for x,y in zip(a,b)] for a,b in zip(values,lim)]
def show(rows):
 for r in rows: print(' '.join('%7.3f'%v for v in r))
if __name__=='__main__':
 import sys
 for name in sys.argv[1:]:
  print(name)
  show(scores(name))
  show(headroom(scores(name),limits()))
