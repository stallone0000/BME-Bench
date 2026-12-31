import numpy as np

AMPS = np.geomspace(.025, 6.4, 17)
NAMES = ('drive','threshold','miss','false','curve')
POOL = np.array([.00625,.01160,.00198,.00131,.01125])
LIMIT = np.array([.00785,.01410,.00255,.00193,.01425])


def grade(truth, result, branch, st, se):
    bank, off, mix, gain, rho, tau, probes, widths = truth
    E = len(mix)
    F = len(branch)
    fitted = []
    for key, shape, lo, hi in [('mix',(E,4),0,1),('gain',(E,20),.2,3.5),
                               ('rho',(F,),.5,180),('tau',(F,),15,1200)]:
        v = result[key]
        if v.dtype != np.float64 or v.shape != shape or not np.all((lo <= v) & (v <= hi)):
            raise ValueError(key)
        fitted.append(v)
    if np.max(abs(fitted[0].sum(1)-1))>1e-7 or np.max(abs(fitted[1].mean(1)-1))>1e-7:
        raise ValueError('normalization')
    def forward(m,g,r,t):
        drive = st.drives(bank,off,m,g,probes)
        th = se.thresholds(drive,widths,r,t)
        act,curves,si = se.summarize(th,branch,AMPS)
        return drive,th,act,curves,si
    p,t,a,c,s = forward(mix,gain,rho,tau)
    pp,tt,aa,cc,ss = forward(*fitted)
    # Ignore SI in the near-empty tail of a recruitment curve.
    active = c.sum(0) >= .4
    return np.array([(np.sum((pp-p)**2)/np.sum(p**2))**.5,
                     np.mean(np.log(np.clip(tt,.025,6.4)/np.clip(t,.025,6.4))**2)**.5,
                     np.sum(a & ~aa)/a.sum(), np.sum(aa & ~a)/(~a).sum(),
                     (.5*np.mean((c-cc)**2)+.5*np.mean((s[active]-ss[active])**2))**.5])
