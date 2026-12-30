from pathlib import Path
import hashlib
import json
import re
import sys

def sources():
    hashes=json.loads((Path(__file__).parent/'sources.json').read_text())
    for name,digest in hashes.items():
        path=Path('/workspace')/name
        if not path.is_file() or path.is_symlink() or path.stat().st_size>1048576:
            raise ValueError(name)
        b=path.read_bytes()
        if b'\x00' in b:
            raise ValueError(name)
        fixed=re.sub(rb'(?ms)(^ *// BEGIN EDIT\n).*?(^ *// END EDIT$)',rb'\1\2',b) if name in ('pairhmm_kernels.cuh','tuningconfigs.hpp') else b
        if hashlib.sha256(fixed).hexdigest()!=digest:
            raise ValueError('changed fixed source in '+name)
        Path(name).write_bytes(b)

def grade():
    data=[list(map(int,line.split())) for line in Path('counts').read_text().splitlines()]
    if len(data)!=60: raise ValueError('panel count')
    def metric(rows):
        l,r,n,u,v,s,w=map(sum,zip(*rows))
        return [l/n,r/n,u/(2*v),s/n,w/(l+r)]
    ok=True
    for i in range(13):
        pooled=i==12
        limits=[.110,.110,.220,.0535,.00605] if pooled else [.112,.112,.224,.055,.00630]
        x=metric(data if pooled else data[5*i:5*i+5])
        misses=[k for k,a,b in zip('LRBSW',x,limits) if a>b]
        print(json.dumps(dict(group='pool' if pooled else i+1,metrics=x,miss=misses)))
        if misses: ok=False
    if not ok: sys.exit(1)
if __name__=='__main__':
    if sys.argv[1]=='sources': sources()
    else: grade()
