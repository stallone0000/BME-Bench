import json,sys,pathlib
r=pathlib.Path(__file__).resolve().parent
for name in sys.argv[1:]:
 p=r/name/'results.json'
 if not p.exists():continue
 d=json.loads(p.read_text())
 s=d['summary']
 print(name,d['counts'],s['elapsed_sec'])
 if 'pooled' not in s: print(d['cases'][-1]);continue
 rows=list(s['regimes'].values())
 for m,a in enumerate(rows+[s['pooled'],dict(zip(s['pooled'],map(max,zip(*(row.values() for row in rows)))))]):
    print(str(m+1) if m<6 else ('mean' if m==6 else 'worst'),*(round(v,6) for v in a.values()))
