from pathlib import Path
import json
a=Path(__file__).resolve().parents[1]
p=a.parents[1]/'tasks'/a.name/'tests/verifier.py'
names=['view_err','thin_err','diff_err','width_err','shift_err','quiet_err']
rows=json.loads((a/'r1/limits.json').read_text())
assert len(rows)==5 and all(len(r)==6 for r in rows)
assert all(r<sum(v)/4 for r,v in zip(rows[0],zip(*rows[1:])))
s=p.read_text()
s=s[:s.index('POOLED_LIMITS =')]+'''POOLED_LIMITS = '''+repr(dict(zip(names,rows[0])))+'''

# In descending order of the number of exposures.
CAPS = [
'''+''.join('    '+repr(dict(zip(names,row)))+',\n' for row in rows[1:])+']\n'+s[s.index('STUDIES_PER_REGIME ='):]
p.write_text(s)
(a/'r1/table').write_text(''.join('|'+label+'|'+'|'.join(map(str,row))+'|\n' for label,row in zip(['Pooled','F=20','F=19','F=18','F=17'],rows)))
