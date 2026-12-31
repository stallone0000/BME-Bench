import json,sys
sys.path.insert(0,'.')
from verify_receipts import *
for k in sys.argv[1:]:
 d=json.loads((results/k/'results.json').read_text())
 print(k,d['reward'],d['runtime'])
 if d['metrics']:
    for name, row in margins(d).items():
        print(name,*[round(v,2) for v in row.values()])
