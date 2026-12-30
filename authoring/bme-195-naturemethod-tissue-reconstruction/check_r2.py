from read_runs import read
from pathlib import Path
import sys
root=Path(__file__).parent
e=root/'evidence/r2/acceptance'
def margins(d):
    return {c["family"]+' '+c["name"]:100*(1-c["detail"]["value"]/c["detail"]["ceiling"]) for c in d['cases'] if "ceiling" in c["detail"]}
if __name__=="__main__":
    for file in sys.argv[1:] or ["dev","holdout"]:
        p=e/(file+'.log')
        if not p.exists() or not p.stat().st_size: continue
        d=read(p)
        m=margins(d)
        print(file,d['counts'],d['meta']['wall_sec'],min(m.values()),max(m.values()))
        for k,val in m.items():
            if not 15<=val<=24:print(k,val)
