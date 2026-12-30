import json,sys
from pathlib import Path
for log in sys.argv[1:]:
    s=Path(log).read_text()
    if not s: continue
    print(log)
    r=json.loads(s[s.index('{'):])
    for row in r['cases']:
        if 'scores' in row['details']:
            print(row['name'].ljust(22),' '.join('%6.3f'%v for v in row['details']['scores'].values()))
