import json, re
from pathlib import Path
base=Path(__file__).resolve().parent
def read(name):
    folder=base/'evidence'/name
    data=json.loads((folder/'results.json').read_text())
    log=(folder/'log').read_text()
    elapsed=re.search(r'real\s+(\d+)m([\d.]+)s',log)
    secs=60*int(elapsed[1])+float(elapsed[2])
    peak=int(re.search(r'peak (\d+)',log)[1])
    reward=float((folder/'reward.txt').read_text())
    return data,secs,peak,reward

def metrics(data):
    return [c['value'] for c in data['cases'] if 'value' in c]

if __name__=='__main__':
    for p in sorted((base/'evidence').glob('*/log')):
        if 'peak ' in p.read_text():
            d,s,m,r=read(p.parent.name)
            print(p.parent.name,s,r,*(round(v,6) for v in metrics(d) if v is not None))
