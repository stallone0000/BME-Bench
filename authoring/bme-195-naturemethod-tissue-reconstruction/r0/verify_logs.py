from pathlib import Path
import re
e=Path(__file__).parent/'evidence/final'
for s in ['dev','unseen','holdout','fresh','strong_competent_baseline','decoupled_or_static']:
    for i in ('1','2') if '_' not in s else ('',):
        f=e/(s+i+'.txt')
        if not f.exists(): continue
        rows=f.read_text().splitlines()
        if len(rows)<19: print(s+i,len(rows),'regimes recorded');continue
        score=next(x for x in rows if x in ('1.0','0.0'))
        time=next(x for x in rows if x.startswith('real'))
        print(s+i,score,time,*[round(float(j),6) for j in rows[12].split()[1:]])
        if i=='2':
            assert rows[:13]==(e/(s+'1.txt')).read_text().splitlines()[:13]
