from pathlib import Path
import json,sys
for f in sys.argv[1:]:
    s=Path(f).read_text()
    if '"counts"' not in s: print(f,'pending');continue
    d=json.JSONDecoder().raw_decode(s[s.index('{\n  "counts"'):])[0]
    print(f,d['counts'],d['reward'])
    for c in d['cases']:
        m=c['metrics']
        if 'value' in m:
            if c['name'].endswith('increment'):print(f"{c['family']:19}",end='')
            print(f" {m['headroom_pct']:7.3f}",end='\n' if c['name'].endswith('bridge') else '')
        elif not c['passed'] or c['name']=='resources':print(c)
