import json,sys
for path in sys.argv[1:]:
 d=json.load(open(path));print(path,d['counts'])
 for name in d['families']['pooled']:
    stats=[(v['value']/v['limit'],v['name'],v['value']) for v in d['cases'] if v['name'].endswith('/'+name)]
    print(name,stats[-1],max(stats[:-1]))
