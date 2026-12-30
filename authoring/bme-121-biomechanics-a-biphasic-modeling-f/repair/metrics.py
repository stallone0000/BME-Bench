from pathlib import Path
import json,sys
root=Path(__file__).resolve().parent
limits=[[.450,.389,.392,1.01,1.26,1.23],[.627,.592,.598,1.24,1.28,1.51]]
def get(d):
 r=root/d
 data=json.loads((r/'results.json').read_text())
 rows=data['cases']
 vals=[list(row['errors'].values()) for row in rows if 'errors' in row]
 mx=[max(a) for a in zip(*vals)]
 mean=[sum(a)/len(a) for a in zip(*vals)]
 return rows,vals,mean,mx,data
def margin(row,b):
 return [100*(1-x/y) for x,y in zip(row,b)]
if __name__=='__main__':
 for d in sys.argv[1:]:
    rows,vals,mean,mx,data=get(d)
    print(d,len(vals),data['counts'],(root/d/'seconds').read_text().strip() if (root/d/'seconds').exists() else '-')
    for row,b in zip([mean,mx],limits): print(' '.join('%.2f'%x for x in margin(row,b)))
