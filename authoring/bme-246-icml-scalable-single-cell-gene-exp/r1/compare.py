import json, sys
from pathlib import Path
def read(key):
    report = json.loads(Path(key+'.json').read_text())
    rows=[list(c['metrics'].values()) for c in report['cases'] if c['name'].startswith('R')]
    rows.append([sum(xs)/len(xs) for xs in zip(*rows)])
    return rows
if __name__=='__main__':
    for k in sys.argv[1:]:
        print(k)
        for r in read(k): print(' '.join('%8.5f'%a for a in r))
