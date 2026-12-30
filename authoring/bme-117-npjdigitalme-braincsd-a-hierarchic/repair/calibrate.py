from stats import data
import statistics as st, math
from pathlib import Path
root=Path(__file__).resolve().parents[1]
t=root.parents[1]/'tasks'/root.name
pilot=[data(p.name) for p in sorted((root/'repair').glob('fit*'))]
assert len(pilot)==5 and all(len(x)==78 for x in pilot)
# Estimate relative variation across independent paired draws, pooling
# variance within each axis because only seven draws exist per row.
draws=pilot+[data("run-39560127-1"),data("release-86528301-1")]
assert all(len(x)==78 for x in draws)
cv=[]
for k in range(6):
    columns=zip(*(x[k:72:6] for x in draws))
    cv.append(math.sqrt(st.mean((st.stdev(x)/st.mean(x))**2 for x in columns)))
print(cv)
rows=[]
for j in range(13):
    lim=[]
    for k in range(6):
        d=[p[6*j+k] for p in draws]
        upper=max(max(d),st.mean(d)*(1+3*cv[k]))
        y=upper/.81 if j<12 else st.mean(d)/.79
        lim.append(f'{math.ceil(y*100000)/100000:.5f}')
    rows.append([f'R{j+1:02}' if j<12 else 'Pooled',*lim])
p=t/'environment/CONTRACT.md'
s=p.read_text()
p.write_text(s[:s.index('| R01 |')] + ''.join('| '+' | '.join(row)+' |\n' for row in rows)+s[s.index('\nThe score is binary'):])
(t/'tests/ceilings').write_text(''.join(' '.join(row)+'\n' for row in rows))
