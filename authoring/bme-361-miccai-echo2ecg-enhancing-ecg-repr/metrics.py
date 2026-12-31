from pathlib import Path
import re
root=Path(__file__).resolve().parent
t=root.parents[1]/'tasks'/root.name
names='Echo EDV EF SV Alignment Retrieval'.split()
limits=[[float(v) for v in x.split(',')] for x in re.findall(r'^(?:limit|worst) = np.array\(\[([^\]]+)\]',(t/'tests/check.py').read_text(),re.M)]
def read(label):
    text=(root/'evidence'/(label+'.log')).read_text()
    rows={a[0]:list(map(float,a[1:])) for a in (s.split() for s in text.splitlines()) if a and a[0] in ['mean','max','elapsed','reward',*map(str,range(12))] and (len(a)==7 or len(a)==2)}
    return rows
def margins(row,key):
    return [100*(1-v/c) for v,c in zip(row[key],limits[key=='max'])]
if __name__=='__main__':
    for p in sorted((root/'evidence').glob('*.log')):
        r=read(p.stem)
        if 'mean' in r:
            print(p.stem,*(list(map(lambda x: round(x,2),margins(r,k))) for k in ['mean','max']))
