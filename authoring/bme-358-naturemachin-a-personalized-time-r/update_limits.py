from pathlib import Path
import sys
root=Path(__file__).resolve().parent
task=root.parents[1]/'tasks'/root.name
pool,worst=sys.argv[1:6],sys.argv[6:]
assert len(worst)==5
(task/'tests/limits.py').write_text('POOL=['+', '.join(pool)+']\nWORST=['+', '.join(worst)+']\n')
file=task/'environment/CONTRACT.md'
lines=file.read_text().splitlines()
i=lines.index('|---|---:|---:|')+1
for k,(x,y) in enumerate(zip(pool,worst)):
    lines[i+k]='|'+lines[i+k].split('|')[1]+'|'+x+'|'+y+'|'
file.write_text('\n'.join(lines)+'\n')
