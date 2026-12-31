from pathlib import Path
import json
import time
for p in sorted(Path('results').iterdir(),key=lambda p:p.stat().st_mtime):
    f=p/'logs/verifier/results.json'
    if f.exists():
        d=json.loads(f.read_text())
        print(p.name,d['counts']['pass'],d['reward'],round(d.get('elapsed_sec',0),1),round(d['cases'][-1].get('metrics',{}).get('combined_mem_gib',0),3))
    else:
        elapsed=round(time.time()-(p/'start.txt').stat().st_mtime,1)
        print(p.name,'running or incomplete',len([l for l in (p/'console.log').read_text().splitlines() if l.startswith('{"id"')]),elapsed)
