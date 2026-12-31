from pathlib import Path
import json,sys
here=Path(__file__).resolve().parent
for label in sys.argv[1:]:
 d=json.loads((here/'results/r2'/(label+'.json')).read_text())
 print(label,d['counts'],d.get('total_verify_sec'),d.get('subprocess_elapsed_sec'),d.get('ru_maxrss_kib'),d.get('cuda_max_reserved_bytes'),d.get('packet_sha256','')[:12])
 for c in d['cases']:
    if not c['passed'] and not 'headroom' in c['detail']:print(c['name'],c['detail'])
 for k,v in d.get('metrics_summary',{}).items():print(k[:9],*(round(x,5) for x in v.values()))
