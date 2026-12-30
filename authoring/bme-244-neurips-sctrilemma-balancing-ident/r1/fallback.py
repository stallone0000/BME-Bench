from pathlib import Path
from textwrap import indent
here=Path(__file__).resolve().parent
s=(here/'before_fallback.sh').read_text()
start=s.index('        # Robust control')
end=s.index('        # Improve count')
s=s[:start]+'''        initial_gain = gain
        def recover(method):
            gain = initial_gain.copy()
'''+indent(s[start:end],'    ')+'''            # Compare count fit with a common dropout and dispersion scale.
            prob = softmax(np.log((1-f)*p+f*soup)+gain[block]+offset+a[:,3:4]*axis,1)
            mu = depth*prob
            for _ in range(2):
                zi = (x==0)/(1+11*(1+mu/32)**(-32))
                mu = depth*prob/(1-(zi*prob).sum(1,keepdims=True))
            ll = x*np.log(mu)-(32+x)*np.log1p(mu/32)
            ll += (x==0)*np.log1p((1+mu/32)**32/11)
            saturated = x*np.log(x.clip(1))-(32+x)*np.log1p(x/32)
            value = float((saturated-ll).mean())
            return value,p,frac

        for method in range(4):
            value,p,frac = recover(method)
            print(method,value,frac,flush=True)
        return p,np.zeros((n,4,24))
PY
'''
s=s.replace('            pc = r@np.linalg.eigh', '''            if method==1:
                r -= .85*aggregate(r)[block]/(n/B)
            if method==2:
                r *= np.sqrt(spikes/spikes.mean())
            if method==3:
                r -= .75*aggregate(r)[block]/(n/B)
                affinity = np.sqrt(x/depth)@np.sqrt(ref.T)
                estimated = softmax(55*affinity,1)@np.log(ref)
                r -= .7*(estimated-estimated.mean(0))
            pc = r@np.linalg.eigh''')
(here/'probe.sh').write_text(s)
