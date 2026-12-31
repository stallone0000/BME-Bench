from pathlib import Path
p=Path('solution/receiver.inc')
s=(Path(__file__).parent/'dev/v2.inc').read_text()
s=s.replace('def infer(','''@njit
def emissions(err, valid, sigma, temp, cap):
    inv = .5/sigma**2
    logs = np.log(sigma)
    out = np.empty(err.shape)
    for t in range(len(err)):
        for j in range(4):
            for c in range(16):
                if not valid[t,j,c]:
                    for k in range(8):
                        out[t,j,c,k] = 1.
                    continue
                floor = np.inf
                for k in range(8):
                    z = err[t,j,c,k]**2*inv[k] + logs[k]
                    out[t,j,c,k] = z
                    floor = min(floor,z)
                for k in range(8):
                    out[t,j,c,k] = np.exp(-min(cap,(out[t,j,c,k]-floor)/temp))
    return out


@njit
def statistics(prob, err, valid, sigma, v, contrast, routes):
    # Noise-scale evidence, precision for the next source fit, and
    # sufficient statistics of the two-path loading regression.
    w = np.zeros(err.shape)
    sig2 = sigma**2
    power = np.zeros(routes.shape)
    norms = np.zeros((2,4,16))
    cross = np.zeros((2,4,16))
    rhs = np.zeros((2,4,16))
    den = np.zeros((4,16))
    num = np.zeros((4,16))
    for t in range(len(err)):
        for j in range(4):
            r = routes[t//32,j]
            z = v[t,j,0,0]
            for c in range(16):
                if not valid[t,j,c]:
                    continue
                avg = square = whitened = 0.
                for k in range(8):
                    e = err[t,j,c,k]
                    p = prob[t,j,c,k]
                    avg += p*e
                    square += p*e*e
                    whitened += p*e*e/sig2[k]
                variance = max(0.,square-avg*avg)
                power[t//32,j] += min(whitened,4.)
                for k in range(8):
                    val = prob[t,j,c,k]/(sig2[k]+variance)
                    w[t,j,c,k] = val
                    a = val*z*z
                    b = -val*z*err[t,j,c,k]
                    norms[r,j,c] += a
                    cross[r,j,c] += a*contrast[k]
                    rhs[r,j,c] += b
                    den[j,c] += a*contrast[k]**2
                    num[j,c] += b*contrast[k]
    return w,power,norms,cross,rhs,den,num


def infer(''')
i=s.index('        cost = (.5*')
j=s.index('        if it < 11:',i)
k=s.index('            # Joint regression',j)
l=s.index('            step =',k)
s=s[:i]+'''        lik = emissions(err,valid,sigma,temp,min(55.,1.25*1.6**it))
        prob = posterior(lik.reshape(n,64,8),h,pi).reshape(n,4,16,8)
'''+s[j:k]+'''        w,power,norms,cor,rhs,den,num = statistics(prob,err,valid,sigma,v,contrast,routes)
        power /= np.maximum(1,packet(valid.sum(-1)))
        absolute = np.log(gain[::32])+.5*np.log(np.maximum(.1,power)/(.83 if it>3 else .97))
        if it < 11:
            # Joint regression for two intercepts and a shared loading slope.
            norms += 50.
            den += 60. - (cor**2/norms).sum(0)
            num += 60.*(.9-beta) - (rhs*cor/norms).sum(0)
'''+s[l:]
s=s.replace('            for k,(diag,cross_term,rhs) in enumerate(blocks):\n                table[k] += 1.18*(rhs-cross_term*step)/diag','            table += 1.18*(rhs-cor*step)/norms')
s=s.replace('if it < 11:\n            # Compare the two return paths using their state-marginal residuals.\n            if it in (1,3,6,9):','if it in (1,3,6,9):\n            # Compare reference paths using the closest contact response.')
i=s.index('                scores = []')
j=s.index('        w,power,norms',i)
s=s[:i]+''.join(line[4:] for line in s[i:j].splitlines(True))+s[j:]
p.write_text(s)
