import json,sys
for name in sys.argv[1:]:
 rows = json.load(open(name+'/results.json'))['cases']
 for tag in ['mean','tail','worst']:
    subset = [list(r['metrics'].values()) for r in rows if 'metrics' in r and (r['name']==tag or (tag=='worst' and r['name'].isdigit()))]
    print(name,tag,*[round(max(x),5) for x in zip(*subset)])
