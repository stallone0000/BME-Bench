import sys,json
for name in sys.argv[1:]:
 data=json.load(open(name))
 print(name,data['counts'])
 for r in data['cases']:
    print(r.get('run','*'),r['family'],*(round(v,5) for v in [r.get('min_gap',0),r.get('max_tip',0),*r.get('rms',{}).values()]),r['failures'])
