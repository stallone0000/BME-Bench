import sys
from statistics import mean
for path in sys.argv[1:]:
    rows=[list(map(float,s.split()[2:12])) for s in open(path) if len(s.split())==13]
    print(path, len(rows))
    report=lambda seq: print(" ".join('%8.5f'%v for v in seq))
    report(map(mean,zip(*rows)))
    report(map(max,zip(*rows)))
    report(map(min,zip(*rows)))
    if len(rows)==36:
        report(max([mean(r[k] for r in rows[j:j+3]) for j in range(0,len(rows),3)]) for k in range(6))
