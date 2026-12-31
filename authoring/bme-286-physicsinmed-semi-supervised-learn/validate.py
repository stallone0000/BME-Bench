from pathlib import Path
import re,sys
lines = Path(sys.argv[1]).read_text().splitlines()
for l in lines:
    if l.startswith('pooled') or l.startswith('max'):
        print(l)
        print('midpoint ceilings', [round(float(x)/.805,2) for x in l.split('[')[1].split(']')[0].split()])
