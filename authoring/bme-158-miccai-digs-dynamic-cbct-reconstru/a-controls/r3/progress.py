from pathlib import Path
import json,time
for tag in ['dev1','dev2','unseen1','unseen2','unseen3','dev3','bstrong','strong','bypass','static','archive','nop','smoke']:
 p=Path('results')/tag
 if not p.exists():continue
 x=p/'logs/verifier/results.json'
 done=(p/'end.txt').is_file()
 if x.is_file():
  d=json.loads(x.read_text())
  print(tag,d['counts'],round(d.get('elapsed_sec',0),1), d['reward'])
  if d['reward']:
   for k in ['pooled_margins_pct','worst_scan_margins_pct']:
    print(k, *[round(z,2) for z in d['cases'][-3]['metrics'][k].values()])
 elif (p/'console.log').exists():
  text=(p/'console.log').read_text()
  recs=[json.loads(s) for s in text.splitlines() if s.startswith('{"id"')]
  print(tag,len(recs), 'done' if done else round(time.time()-(p/'start.txt').stat().st_mtime),[(i+1,r.get('error','')[:40]) for i,r in enumerate(recs) if not r['passed']][:3],text[-60:] if not recs else '')
