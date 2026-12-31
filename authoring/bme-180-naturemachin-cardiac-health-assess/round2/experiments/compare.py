from summary import data
import sys
for prefix in sys.argv[1:]:
    dev,panel=[data(prefix+'-'+n+'.log')['metrics'] for n in ('dev','panel')]
    gate=data('pilot-oracle.log')['metrics']
    for r in dev:
        print(r,','.join(k for k in dev[r] if gate[r][k]['value']>(dev[r][k]['value']+panel[r][k]['value'])/1.61))
    print(prefix,[(a,round(m['value'],3)) for a,m in dev['Pooled'].items()])
