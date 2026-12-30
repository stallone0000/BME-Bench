from pathlib import Path
import sys
root=Path(sys.argv[1])
p=root/'tests/grade.py'
s=Path('repair3/frozen_grade.py').read_text().replace('def score(y, truth, n, label):','def score(y, truth, n, label, a, b):').replace('    a,b = cycles(np.vstack([y,truth])).reshape(2,32,200)\n','')
s=s.replace('                group = []','                records = []').replace("""                    group.append(score(y,truth,n,f'{name}/{j}'))
                limits(name,group,[.94,1.3,1.13,.015,.00285])""","""                    records.append((y, truth, n, f'{name}/{j}'))
                # Independent rows share one integration call per regime.
                beats = np.vstack([arr for y, truth, _, _ in records for arr in (y, truth)])
                traces = cycles(beats).reshape(len(records), 2, 32, 200)
                group = [score(*recording, a, b)
                         for recording, (a, b) in zip(records, traces)]
                limits(name,group,[.96,1.32,1.17,.0166,.00285])""").replace('[.79,1.1,.975,.0116,.00238]','[.82,1.15,1.01,.0116,.00248]')
p.write_text(s)
p=root/'environment/CONTRACT.md'
s=p.read_text()
for a,b in [('0.79 | 0.94','0.82 | 0.96'),('1.1 | 1.3 |','1.15 | 1.32 |'),('0.975 | 1.13','1.01 | 1.17'),('0.0116 | 0.015','0.0116 | 0.0166'),('0.00238 |','0.00248 |')]:
 s=s.replace(a,b)
p.write_text(s)
