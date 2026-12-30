import sys,json,pathlib
for name in sys.argv[1:]:
 p=pathlib.Path(__file__).parent/name/'results.json'
 if not p.exists():continue
 j=json.loads(p.read_text()); print(name,j['reward'],j['counts'],j['elapsed_sec'])
 def get(key):
  return [c['metrics'][key] for c in j['cases'] if key in c.get('metrics',{})]
 for vec in [get('score'),get('max_regime'),*get('scores')]:
  print(' '.join(f'{x:.6f}' for x in vec if x is not None))
