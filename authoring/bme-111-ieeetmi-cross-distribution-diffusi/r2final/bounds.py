from pathlib import Path
import json,statistics
for metric in ['attenuation','temporal','section','calibration','projection']:
    means=[]
    peaks=[]
    for name in ['dev1','fresh1','unseen1']:
        file=Path(name)/'verifier/results.json'
        values=[x['value'] for x in json.loads(file.read_text())['cases'] if x['name'].endswith('/'+metric)]
        means.append(statistics.mean(values))
        peaks.append(max(values))
    for name,v in [('mean',means),('maximum',peaks)]:
        print(metric,name,*(round(x*1e6,2) for x in v),'range',max(max(v)/.85,v[-1]/.82)*1e6,min(v)/.76*1e6)
