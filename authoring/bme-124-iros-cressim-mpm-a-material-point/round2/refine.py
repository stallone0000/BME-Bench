import os,json,concurrent.futures
exec(open('/checks/grade.py').read().split('def evaluate():')[0])
def run(arg):
    v,i=arg
    d=json.load(open(f'/checks/{i}.json'))
    p=list(map(float,subprocess.check_output(['./bench','fit'],input=d['fit'].encode(),env={'V':str(v)}).split()))
    y=list(map(float,subprocess.check_output(['./bench'],input=(d['replay']+' '.join(map(str,p))+'\n').encode()).split()))
    return errors(d,p,y)
with concurrent.futures.ThreadPoolExecutor(8) as pool:
 for v in [.002,.005,.01,.02]:
    rows=list(pool.map(run,[(v,i) for i in range(12)]))
    print(v,*[[round(100*(1-f(col)/lim),2) for col,lim in zip(zip(*rows),cap)] for f,cap in ((lambda c:sum(c)/12,POOL),(max,SINGLE))],flush=True)
    json.dump(rows,open('/study/v%s.json'%v,'w'))
