from pathlib import Path
a=Path(__file__).resolve().parent
d=a.parents[1]/'tasks'/a.name
inv=(a/'prelim2/inverse.py').read_text()
reg=(a/'registration.py').read_text().replace('def _register(atlas, observed):','def _register(atlas, observed, retry=False):').replace('starts = 32','starts = 192 if retry else 56').replace('9147)','9147 + int(retry))').replace('max(1.,8.-step)*1.','max(1.,8.-step)').replace('    return idx[sel],F[sel],coef[sel]','''    result = idx[sel],F[sel],coef[sel]
    if not retry:
        weak = np.nonzero(cost[sel] > .22*n)[0]
        if weak.size:
            alt = _register(atlas[weak],observed[weak],True)
            err = np.log1p(np.sum((alt[1]@alt[2]-observed[weak])**2,-1)).sum(-1)
            better = err < cost[sel][weak]
            for old,new in zip(result,alt):
                old[weak[better]] = new[better]
    return result''')
inv=inv[:inv.index('def _register')]+reg+inv[inv.index('def _fit'):]
(d/'solution/inverse.py').write_text(inv)
