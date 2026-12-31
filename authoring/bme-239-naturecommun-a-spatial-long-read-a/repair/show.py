import sys, json, pathlib
for p in sys.argv[1:]:
 f=pathlib.Path(p)/'results.json'
 if not f.exists():continue
 d=json.loads(f.read_text())
 print(p,d['counts'],d.get('elapsed_sec'),d.get('fatal_error',''))
 for g, row in d.get('metrics',{}).items():
    print(g.ljust(7),' '.join('%7.5f %5.1f%%'%(c['value'],c['headroom_pct']) for c in row.values()))
