from view import load
import sys
for n in sys.argv[1:]:
    res=load(n)
    print(n)
    for k,v in res['limits']['pooled'].items():
        reg=res['limits']['regime'][k]
        vals=[c['metrics'][k] for c in res['cases'] if 'metrics' in c]
        print(k,round(res['pooled_metrics'][k],4),round(100*(1-res['pooled_metrics'][k]/v),2),[round(100*(1-x/reg),2) for x in vals])
