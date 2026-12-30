import sys,json
from pathlib import Path
a,b=sys.argv[1:3]
x,y=[json.loads(Path(i+'/results.json').read_text()) for i in [a,b]]
for k in ('pooled','worst','regimes','diagnostics','conservation_max'):
 assert x['summary'][k]==y['summary'][k],k
print('same values',a,b)
