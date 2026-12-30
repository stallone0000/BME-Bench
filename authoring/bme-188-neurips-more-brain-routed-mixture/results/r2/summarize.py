import json,sys
for name in sys.argv[1:]:
 d=json.load(open(name+'.json'))
 print(name,d['counts'], d['resources'])
 for k,row in d['metrics'].get('per_regime',{}).items():print(k[:3],*(f'{x:.6f}' for x in row.values()))
 for k in ('pooled','worst_regime'):print(k,*(f'{x:.6f}' for x in d['metrics'].get(k,{}).values()))
 for c in d['cases']:
  if not c['passed'] and c['id']!='regime_accuracy_sla' and c['family']!='pooled_accuracy_sla':print(c['id'],str(c['info'])[:110])
