import json,sys
for file in sys.argv[1:]:
 print(file)
 d=json.load(open(file));print(d['counts'])
 rows=[c for c in d['cases'] if 'value' in c]
 for c in d['cases']:
  if 'error' in c:print(c);break
 for i in range(13):
  print(i,' '.join('%9.7f'%(c['value'] or 0) for c in rows[i*6:i*6+6]))
 if len(rows)==78:print('max',' '.join('%9.7f'%max(c['value'] for c in rows[j:72:6]) for j in range(6)))
