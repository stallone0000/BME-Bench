from pathlib import Path
a=Path(__file__).resolve().parent
p=a/'sync'
s=(a/'sync6').read_text()
i=s.index('    integer = lag')
j=s.index('    for idx, start')
s=s[:i]+'''    def refine(rows, lag):
'''+''.join('    '+line for line in s[i:j].splitlines(True))+'''        return out,cost
    out,cost = refine(rows,lag)
'''+s[j:]
s=s.replace('    return out[:len(c)].reshape(b,n,3)','''    aligned = out[:len(c)].reshape(b,n,3)
    # Neighboring epochs constrain each other's knot gains. Check the
    # common fit for whole-sample aliases hidden by free local tap gains.
    pilot = fit(wrist,aligned,.003,2,4)
    high = np.diff(pilot.reshape(-1,600,3),2,axis=1)
    suspect = np.flatnonzero(np.nanmedian(power(high),axis=1) > .032**2)
    search = (np.arange(4)[:,None]+np.linspace(.10,.90,9)).ravel()
    for row in suspect:
        variants,loss = refine(np.full(len(search),row),search)
        pick = loss.argmin()
        if loss[pick] < cost[row]:
            out[row] = variants[pick]
    return aligned''')
p.write_text(s)
