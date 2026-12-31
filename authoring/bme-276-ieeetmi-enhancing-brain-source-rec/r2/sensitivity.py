from pathlib import Path
import json,sys
r=Path(__file__).resolve().parent
f=r/sys.argv[1]
def read(path):
    return json.loads((r/path/'results.json').read_text())['summary']
def values(path):
    m=read(path)
    return dict(m['regimes'],Pooled=m['pooled'])
e=json.loads((f/'evidence.json').read_text())
limits=e['limits']
paths=['devB','calB','balanced/validation1']+[f'v{i}/validation1' for i in range(2,int(f.name[1:])+1)]
out={}
for path in paths:
    assert (r/path/'submission.sha256').read_bytes()==(f/'dev1/submission.sha256').read_bytes()
    v=values(path)
    m={g:{k:100*(1-v[g][k]/c) for k,c in cols.items()} for g,cols in limits.items()}
    percent=[x for row in m.values() for x in row.values()]
    print(path,min(percent),max(percent))
    out[path]={'margins_against_final_limits':m,'min_pct':min(percent),'max_pct':max(percent)}
    assert len(percent)==25 and min(percent)>0
(f/'sensitivity.json').write_text(json.dumps(out,indent=2)+'\n')
