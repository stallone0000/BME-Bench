from stats import data
import statistics as st, math
from pathlib import Path
root=Path(__file__).resolve().parents[1]
t=root.parents[1]/'tasks'/root.name
pilot=[data(p.name) for p in sorted((root/'repair').glob('fit*'))]
assert len(pilot)==5 and all(len(x)==78 for x in pilot)
rows=[]
for j in range(13):
    lim=[]
    for k in range(6):
        d=[p[6*j+k] for p in pilot]
        # Use a dispersion allowance for upper-tail regime draws.
        upper=max(max(d),st.mean(d)+1.7*max(st.stdev(d),st.mean(d)*[.022,.065,.026,.032,.09,.009][k]))
        if k==4:
            # Estimate pair-to-pair spread on network changes separately.
            upper=max(upper,1.26*st.mean(d))
        upper=max(upper,data("run-39560127-1")[6*j+k],data("run-7112901-1")[6*j+k])
        y=upper/.81 if j<12 else st.mean(d)/.785
        lim.append(f'{math.ceil(y*100000)/100000:.5f}')
    rows.append([f'R{j+1:02}' if j<12 else 'Pooled',*lim])
p=t/'environment/CONTRACT.md'
s=p.read_text()
p.write_text(s[:s.index('| R01 |')] + ''.join('| '+' | '.join(row)+' |\n' for row in rows)+s[s.index('\nThe score is binary'):])
(t/'tests/ceilings').write_text(''.join(' '.join(row)+'\n' for row in rows))
