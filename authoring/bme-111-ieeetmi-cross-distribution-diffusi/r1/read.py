import sys, json
from pathlib import Path
import numpy as np
for label in sys.argv[1:]:
    path = Path(__file__).parent /label/'results.json'
    j=json.loads(path.read_text())
    print(label, j['counts'],round(j.get('seconds',0),1))
    arr=np.array([list(c['metrics'].values()) for c in j['cases'] if 'metrics' in c])
    if not len(arr):
        print(j['cases'][0])
        continue
    print('Atten     Temporal   Section   Drift     Stripe   Projection')
    fmt=lambda a:' '.join('%8.6f'%x for x in a)
    for i,row in enumerate(arr):print(fmt(row),j['cases'][i]['family'])
    print(fmt(arr.mean(0)),'pooled')
    print(fmt(arr.max(0)),'worst')
