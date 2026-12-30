"""Independent aggregation using the private per-frame evidence."""
from margins import *
from statistics import fmean
from math import isclose
def check_run(name):
    j=read(name)
    idx={c['name']:c for c in j['cases']}
    groups = [n.split('/')[0] for n in idx if n.endswith('/mean')]
    assert len(groups)==6
    assert len(idx)==len(j['cases'])==123
    all_rows=[]
    def check(metric_rows,case,cap):
        m={k:fmean(row[k] for row in metric_rows) for k in axes}
        assert all(isclose(case['metrics'][k],m[k],rel_tol=1e-12) for k in axes)
        assert case['pass']==all(m[k]<=b for k,b in zip(axes,cap))
    for g in groups:
        rows=[]
        for seq in range(3):
            measurements=[idx[f'{g}/{seq}/{e}']['metrics'] for e in range(5)]
            check(measurements,idx[f'{g}/sequence{seq}'],limits[2])
            rows.extend(measurements)
        check(rows,idx[g+'/mean'],limits[1])
        all_rows.extend(rows)
    pooled=[]
    for axis,bound in zip(axes,limits[0]):
        m=fmean(v[axis] for v in all_rows)
        c=idx['pooled/'+axis]
        assert isclose(m,c['value'],rel_tol=1e-12) and c['pass']==(m<=bound)
        pooled.append(m)
    assert j['reward']==float(all(c['pass'] for c in idx.values()))
    print(name,'matched',len(all_rows),'frames, 18 patients, 6 regimes, 6 pooled checks, reward',j['reward'])
    return all_rows

if __name__=='__main__':
    for name in sys.argv[1:]:
        rows=check_run(name)
        print('Bed RMS means by epoch',*[round(fmean(c['bed'] for c in rows[i::5]),7) for i in range(5)])
