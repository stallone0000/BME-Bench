from pathlib import Path
import json,sys
def metrics(path):
    data=[]
    for l in (path/'run.log').read_text().splitlines():
        a=l.split()
        if not a or a[0][:1]!='r' and a[0]!='pool' or len(a)<10: continue
        x=list(map(float,a[1:6]))
        caps=[.0432,.0385,.129,.183,.112]
        if a[0]!='pool':
            adverse=int(a[0][1:]) in (1,3,5,8,9,10,11)
            caps=[(.131-x[1])/1.25,(.131-x[0])/1.25,.192 if adverse else .112,.278,.177 if adverse else .106]
        data.append((a[0],x,[100*(1-v/c) for v,c in zip(x,caps)],list(map(int,a[6:9])),a[9]))
    return data
if __name__=='__main__':
 for arg in sys.argv[1:]:
    path=Path(arg)
    if (path/'verifier/results.json').exists():
        r=json.loads((path/'verifier/results.json').read_text())
        print(arg,r['counts'],r['families'].get('respiratory_step',{}).get('values',{}).get('center'),[(k,v.get('failed')) for k,v in r['families'].items() if not v['passed']])
    elif (data:=metrics(path)):
        print(arg,data[-1], [min((round(item[2][i],2),item[0]) for item in data[:-1]) for i in range(5)])
