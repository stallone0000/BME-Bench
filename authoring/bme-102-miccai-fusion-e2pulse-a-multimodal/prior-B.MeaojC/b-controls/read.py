import sys,json
for p in sys.argv[1:]:
 d=json.load(open(p));print(p,d['counts'])
 for c in d['cases']:
    if c['family'] in ['execution','pooled'] or not c['pass']:print(c)
