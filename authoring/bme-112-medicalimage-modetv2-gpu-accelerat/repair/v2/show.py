import json,sys
for p in sys.argv[1:]:
 c=json.load(open('repair/'+p+'/results.json'))['cases']
 print(p,c[1] if len(c)>1 else c)
 rows=[list(x['metrics'].values()) for x in c if 'metrics' in x]
 for row in [[x['value'] for x in c if 'value' in x],list(map(max,zip(*rows)))]+rows:
  print(' '.join('%9.6f'%x for x in row))
