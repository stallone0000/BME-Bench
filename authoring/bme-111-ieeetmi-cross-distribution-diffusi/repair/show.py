import json,sys
for f in sys.argv[1:]:
 print(f)
 rows=[r['value'] for r in json.load(open(f))['cases'] if 'value' in r]
 for i in range(0,len(rows),6): print(i//6,*['%.7f'%x for x in rows[i:i+6]])
