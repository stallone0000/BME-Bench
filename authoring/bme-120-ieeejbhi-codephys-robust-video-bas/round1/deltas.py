from pathlib import Path
import json,sys
root=Path(__file__).resolve().parents[1]/'a-controls'
for path in sorted((root/sys.argv[1]).glob('*/results.json')):
 if path.parent.name.endswith('repeat'):continue
 r=json.loads(path.read_text())
 v=[c for c in r['cases'] if 'ceiling' in c]
 w=v[-6:]+[max(v[j:-6:6],key=lambda x:x['value']) for j in range(6)]
 m=[(1-x['value']/x['ceiling'])*100 for x in w]
 print('%14s'%path.parent.name,' '.join('%5.2f'%x for x in m))
