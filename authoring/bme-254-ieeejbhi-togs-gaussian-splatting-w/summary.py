import sys
from pathlib import Path
def parse(path):
    lines=Path(path).read_text().splitlines()
    values={row.split()[0]:row.split()[1:] for row in lines if row}
    rows=[[float(x) for x in row.split()[2:]] for row in lines if row.startswith('regime ')]
    return values,rows
def stats(path,ceilings):
    d,rows=parse(path)
    print(path,len(rows),d.get('seconds'),d.get('peak'),d.get('reward'))
    if len(rows)<12:return
    caps=[c[:] if i not in (7,11) else c[:3]+[.0516,.092]+c[5:] for i,c in enumerate([ceilings[1]]*len(rows))]
    for axis,ceiling in zip(('pooled','worst'),ceilings):
        vals=list(map(float,d[axis]))
        if axis=='worst':
            ratios=[max(r[j]/c[j] for c,r in zip(caps,rows)) for j in range(6)]
            print("tightest regime margins",' '.join(f'{100*(1-v):.2f}' for v in ratios))
            continue
        print(axis,' '.join(f'{v:.6f}' for v in vals),'slack',' '.join(f'{100*(1-v/l):.2f}' for v,l in zip(vals,ceiling)))
    print('violations', [sum(x>l for x,l in zip(row,cap)) for row,cap in zip(rows,caps)])
if __name__=='__main__':
    t=Path(__file__).resolve().parents[2]/'tasks'/Path(__file__).resolve().parent.name
    import ast
    limits=[ast.literal_eval(l.split('np.array(')[1][:-1]) for l in (t/'tests/verify.py').read_text().splitlines() if l.startswith(('MAX =','POOL ='))]
    for path in sys.argv[1:]:stats(path,limits)
