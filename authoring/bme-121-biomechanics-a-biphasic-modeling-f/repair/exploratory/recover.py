from pathlib import Path
p=Path('solution/fit.py')
s=p.read_text()
i=s.index('    active=np.r_')
j=s.index('    return transfer')
# Solve clean refit again for alternative registration sets.
k=s.index('    def guess(')
s=s[:i]+'''    def refit(good,x):
'''+''.join('    '+l for l in s[i:k].splitlines(True))+'''        return clean.cost,good,unpack(clean.x)
    cost,good,x=refit(good,x)
    if cost>70:
        # Try alternative load bands, then exchanges of high-leverage frames.
        order=p.argsort()
        trials=[(cost,good,x)]
        for indices in [order[4:],order[:-4]]:
            trials.append(refit(np.sort(indices),initial))
        cost,good,x=min(trials,key=lambda a:a[0])
        if cost>70:
            # Rank swaps by their linearized profiled residuals.
            R=residual(x)
            J=derivative(x).reshape(N,6,-1)
            swaps=[]
            for i in good:
                for j in np.setdiff1d(np.arange(N),good):
                    rows=np.sort(np.r_[good[good!=i],j])
                    A=J[rows].reshape(-1,len(x))
                    b=R[rows].ravel()
                    swaps.append((np.linalg.norm(A@np.linalg.lstsq(A,b,rcond=None)[0]-b),rows))
            for _,rows in sorted(swaps,key=lambda a:a[0])[:4]:
                trials.append(refit(rows,x))
            cost,good,x=min(trials,key=lambda a:a[0])
'''+s[i:]
p.write_text(s)
