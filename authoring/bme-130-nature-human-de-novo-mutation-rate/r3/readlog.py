import json, re, sys
from pathlib import Path

def read(name):
    s=Path('logs', name+'.log').read_text()
    d=json.loads(next(l for l in s.splitlines() if l.startswith('{"cases"')))
    d['wall']=int(re.search(r'wall_ns (\d+)',s)[1])/1e9
    d['peak']=int(re.search(r'peak_bytes (\d+)',s)[1])
    d['reward']=float(re.search(r'reward ([01].0)',s)[1])
    d['gates']=[x for x in d['cases'] if 'limit' in x]
    return d

if __name__=='__main__':
    for name in sys.argv[1:]:
        d=read(name)
        print(name,d['counts'],d['wall'],d['reward'])
        for i,x in enumerate(d['gates']):
            if i%6==0: print(x['family'].ljust(12),end=' ')
            print(round(x.get('value',0),6),end=' ' if i%6<5 else '\n')
