import json,sys
from pathlib import Path
for d in sys.argv[1:]:
 rows=[x for x in json.loads((Path(d)/'results.json').read_text())['cases'] if 'value' in x]
 print(d)
 for i in range(6):
  col=rows[i::6]
  print(col[0]['name'],*(round(x['value']*1000,4) for x in col))
