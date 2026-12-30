from pathlib import Path
import json
for item in sorted(Path('runs').glob('oracle-*-1')):
    if 'summary ' not in item.read_text():
        print(item,'running')
        continue
    d=json.loads(item.read_text().split('summary ')[1].splitlines()[0])
    print(item)
    pool=d['pool']
    rows=d['groups']
    margins=[100*(1-x/y) for x,y in zip(pool,[4.62,22.8,2.14,2.4,1.9])]
    worst=[max(x) for x in zip(*rows)]
    margins += [100*(1-x/y) for x,y in zip(worst,[6.9,27.5,2.81,2.99,2.25])]
    margins += [100*(pool[5]/85-1),100*(1-pool[6]/315)]
    print(' '.join(f'{x:.2f}' for x in margins))
