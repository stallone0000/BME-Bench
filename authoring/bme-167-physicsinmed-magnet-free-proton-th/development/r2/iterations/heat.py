from pathlib import Path
p=Path('../../tasks')/Path.cwd().name/'solution/fit.inc'
s=p.read_text().replace('                ix = np.argsort(solo)[:125]','''                ix = np.argsort(solo)[:125]
                if paired:
                    ix = np.flatnonzero((ids[owner]!=cols)&(w[owner]>0))''').replace('                    l,r2 = np.triu_indices(len(ix),1)','''                    top = np.argsort(solo)[:165]
                    l,r2 = np.triu_indices(len(top),1)
                    ix0,ix = ix,top''').replace('                    p,q = owner[a],owner[b2]','                    p,q = owner[a],owner[b2]\n                    ix = ix0').replace('[:115]', '[:(1200 if paired else 115)]')
s=s.replace('            for step in range(22):','            for step in range(5 if paired else 22):')
s=s.replace('                if quality(trial)[0]==0. and max(updated)<max(ratios) and min(updated)>min(ratios):','''                if (quality(trial)[0]==0. and min(updated)>min(ratios) and
                    max(np.r_[risk(trial)[0],risk(trial)[1]]) < max(np.r_[ratios,risk(best)[1]])):''')
p.write_text(s)
