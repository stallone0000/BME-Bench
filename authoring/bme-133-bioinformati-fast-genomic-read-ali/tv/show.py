import json,sys
for name in sys.argv[1:]:
 print(name)
 for c in json.load(open('runs/'+name+'/results.json'))['cases'][1:13]:
    print('%30s'%c['name'],*(f'{x:.6f}' for x in c.get('metrics',{}).values()),c.get('error',''))
