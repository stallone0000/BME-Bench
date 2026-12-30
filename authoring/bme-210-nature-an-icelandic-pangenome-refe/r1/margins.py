import json,sys
for f in sys.argv[1:]:
 try: s=json.load(open(f))
 except: continue
 for k,v in s['families'].items():
  if 'headroom_pct' in v:print(k,v['headroom_pct'])
