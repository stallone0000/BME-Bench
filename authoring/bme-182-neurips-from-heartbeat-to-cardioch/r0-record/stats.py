from pathlib import Path
import sys
for name in sys.argv[1:]:
    f=Path('results')/name
    print(name)
    lines=f.read_text().splitlines()
    rows=[list(map(float,line.split()[2:])) for line in lines if line.startswith('regime')]
    if rows:
        print('max',*(round(max(c),7) for c in zip(*rows)))
        print('avg',*(round(sum(c)/len(c),7) for c in zip(*rows)))
