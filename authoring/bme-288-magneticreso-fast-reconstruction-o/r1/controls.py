from pathlib import Path
d=Path('../../tasks')/Path.cwd().name
s=(d/'solution/solve.sh').read_text()
# Conventional phase correction on a per-shot basis using odd-even intercepts.
s=s[:s.index('        # Infer a shared')]+'''        # Profile even and odd echo intercepts separately for each voxel.
        for width,pen in [(.9,.18),(.65,.10),(.55,.065),(.48,.05),(.46,.05)]:
            v = z*np.exp(-1j*f[:,:,None]*t)
            info = np.zeros_like(f)
            grad = np.zeros_like(f)
            for parity in [0,1]:
                sl = slice(parity,None,2)
                b = v[:,:,sl]
                offset = b.sum(-1,keepdims=True)
                for _ in range(3):
                    err = np.angle(b*offset.conj())
                    w = abs(b)**1.5/(1+(err/width)**4)
                    offset = (b*w).sum(-1,keepdims=True)
                tau = t[sl]
                dt = tau-(w*tau).sum(-1,keepdims=True)/(1e-10+w.sum(-1,keepdims=True))
                info += (w*dt**2).sum(-1)
                grad += (w*dt*err).sum(-1)
            coef = smooth(f+grad/(info+1e-7),np.minimum(info/.011,2)*np.sqrt(quality),pen)
            f = coef @ low.T
'''+s[s.index('        return np.clip'):]
s=s[:s.index('    # Recover channel')]+'''    # Robust alternating pilot LS with Huber residual weights.
    p = scan['pilot'].reshape(nshots,n_coil,-1)
    maps = scan['moving'][:,:,::2,::2].reshape(p.shape)
    gain = np.ones((nshots,n_coil,1),complex)
    w = np.ones_like(p.real)
    for _ in range(12):
        a = maps*gain
        mag = (w*a.conj()*p).sum(1,keepdims=True)/((w*abs(a)**2).sum(1,keepdims=True)+1e-10)
        w = np.minimum(1,.06/(abs(p-a*mag)+1e-8))
        pred = maps*mag
        update = ((w*pred.conj()*p).sum(-1,keepdims=True)+.002)/(
            (w*abs(pred)**2).sum(-1,keepdims=True)+.002)
        gain = update/np.exp(np.log(update).mean(1,keepdims=True))
'''+s[s.index('    noise ='):]
Path('a-controls/strong_competent_baseline').write_text(s)
s=(d/'solution/solve.sh').read_text().replace('    noise =','    gain[:] = np.exp(np.log(gain).mean(0,keepdims=True))\n    noise =')
Path('a-controls/decoupled_or_static').write_text(s)
