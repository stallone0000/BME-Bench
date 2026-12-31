import json,sys,pathlib
for f in sorted(pathlib.Path("results").glob("*/results.json")):
 if sys.argv[1:] and f.parent.name not in sys.argv[1:]: continue
 d=json.loads(f.read_text())
 print(f.parent.name,d['elapsed_sec'],d['counts'])
 def fmt(m):return ' '.join(f'{x:.5f}' for x in m.values() if x is not None)
 print('pool',fmt(d["pooled_metrics"]))
 for reg,m in d['regime_metrics'].items(): print(reg[:3],fmt(m))
