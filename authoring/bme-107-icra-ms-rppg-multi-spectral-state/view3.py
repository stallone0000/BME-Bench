import json,sys
for name in sys.argv[1:]:
 d=json.load(open('repair3/'+name+'/results.json'))
 print(name,d['counts'])
 for axis in ['pulse','increment','contrast','response','rate','change']:
  vals={c['name'].split('/')[0]:c['value'] for c in d['cases'] if c['name'].endswith('/'+axis) and 'value' in c}
  if vals:print(axis,vals.pop('pooled'),max(vals.values()),max(vals,key=vals.get))
