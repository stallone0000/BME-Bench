from pathlib import Path
import json,sys
root=Path(__file__).resolve().parents[1]/'results/r1'
def read(run):
 d=json.loads((root/run/'results.json').read_text())
 print(run,d['counts'])
 return [c for c in d['cases'] if 'scores' in c]
ref=read(sys.argv[1])
for r in sys.argv[2:]:
 cmp=read(r)
 for j in range(0,len(cmp),6):
    print(cmp[j]['family'],*(round(w['value']/v['value'],3) for v,w in zip(ref[j:j+6],cmp[j:j+6])))
for j in range(0,len(ref),6):
 print(ref[j]['family'],*('%.3g'%(v['value']*1.21) for v in ref[j:j+6]))
