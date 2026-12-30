import sys,json,statistics
from pathlib import Path
for name in sys.argv[1:]:
    path=Path(name)/'verifier/results.json'
    data=json.loads(path.read_text())['cases'] if path.exists() else json.load(sys.stdin)
    print(name, len(data),data[-1])
    for axis in ('attenuation','temporal','section','calibration','projection'):
        values=[x['value']*1000 for x in data if x['name'].endswith('/'+axis)]
        if values: print(axis, round(statistics.mean(values),5),round(max(values),5), ' '.join(f'{v:.4f}' for v in values))
