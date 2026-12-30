import json,sys,pathlib
for f in sys.argv[1:]:
 d=json.loads(pathlib.Path(__file__).with_name(f+'.json').read_text())
 print(f,d['counts'],d['meta'].get('total_sec'))
 for k in ('pooled_sla','R1','R2','R3','R4'):
  print(k,*(f"{z['value']:.5f}" for z in d['cases'] if z['family']==k))
 if not d['meta'].get('pooled_losses'):print(d['cases'][-1])
