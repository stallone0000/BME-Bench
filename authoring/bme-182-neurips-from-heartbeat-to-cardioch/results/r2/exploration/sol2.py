from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
def old(rel):
    return (a.parents[1]/'easy-pool'/(a.name+'__round-1')/rel).read_text()
s=old('solution/frontend.py')
s=s.replace('    y = whiten(np.nan_to_num(y)-.11*np.exp(-.5*((t-512)/12.)**2), ar)', '''    lead = np.flatnonzero(present) % 12
    taps = calibration['tap'].astype(int)
    ratios = calibration['echo']
    tau, ratio = taps[lead, None], ratios[lead, None]
    pwave = .11*np.exp(-.5*((t-512)/12.)**2)
    y = whiten(np.nan_to_num(y)-(pwave+ratio*pwave[(t-tau)%600])/(1+ratio), ar)''')
s=s.replace('        wave = whiten(pulse(clocks[k][None]-grid[:, None], k), ar)','''        direct = pulse(clocks[k][None]-grid[:, None], k)
        wave = whiten((direct+ratios[:, None, None]*direct[:, (t-taps[:, None])%600].transpose(1, 0, 2))
                      /(1+ratios[:, None, None]), ar)''')
s=s.replace('''        num = (valid*clipped) @ wave.T
        den = valid.astype(float) @ (wave**2).T''','''        num = np.empty((len(y), len(grid)))
        den = np.empty_like(num)
        for ch in range(12):
            rows = lead == ch
            num[rows] = (valid[rows]*clipped[rows]) @ wave[ch].T
            den[rows] = valid[rows].astype(float) @ (wave[ch]**2).T''')
s=s.replace('''            region = abs(clock) < (57+100*k)
            w, dw = template(clock[region]-a[:, k:k+1], k)
            ampl = np.exp(a[:, k+2:k+3])''','''            region = abs(clock-12) < (68+104*k)
            w, dw = template(clock[region]-a[:, k:k+1], k)
            echo, decho = template(clock[(t[region]-tau)%600]-a[:, k:k+1], k)
            w += ratio*echo
            dw += ratio*decho
            ampl = np.exp(a[:, k+2:k+3])/(1+ratio)''')
(t/'solution/frontend.py').write_text(s)
s=old('solution/inverse.inc')
s=s.replace('def prediction(model, s):', '''def rotation(theta):
    c, d = np.cos(theta), np.sin(theta)
    z = np.zeros_like(c)
    return np.stack([c, -d, z, d, c, z, z, z, z+1], axis=1).reshape(-1, 3, 3)


def register(model, s):
    # Jointly localize surveyed markers and the translation, in phase space.
    index = np.flatnonzero(s['unlocked'])
    if s['tick'] == 0:
        model.detent = np.zeros(len(s['rhythm']), dtype=int)
        possible = rotation(np.arange(-3, 4)*np.pi/12)
        motion = s['marker'] @ (possible[:, :2, :2]-np.eye(2)).transpose(0, 2, 1)
        model.path = np.sum(s['ray']*motion, axis=2)
        grid = np.arange(-48, 49)*.10
        model.xy = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
        phase = model.xy@s['ray'].T * (2*np.pi/s['pitch'])
        model.table = np.concatenate([np.cos(phase), np.sin(phase)], axis=1).astype('f')
    last = model.detent.copy()
    info = np.zeros((len(last), 2, 2))
    lateral = np.zeros((len(last), 2))
    if len(index):
        residual = s['fringe'][index, None]-model.path
        arg = residual.reshape(-1, 24)*(2*np.pi/s['pitch'])
        probe = np.concatenate([np.cos(arg), np.sin(arg)], axis=1).astype('f')
        match = (probe @ model.table.T).reshape(len(index), 7, -1)
        choice = match.reshape(len(index), -1).argmax(1)
        detent, best = np.divmod(choice, len(model.xy))
        model.detent[index] = detent-3
        fit = model.xy[best]
        obs = residual[np.arange(len(index)), detent]
        ray = s['ray']
        for _ in range(4):
            e = obs - fit@ray.T
            e -= s['pitch']*np.rint(e/s['pitch'])
            weight = 1/(.048**2*(1+.015*np.exp(np.minimum(.5*(e/.048)**2, 26))))
            h = ray.T @ (weight[..., None]*ray)
            fit += np.linalg.solve(h, ((weight*e) @ ray)[..., None])[..., 0]
        lateral[index], info[index] = fit, h
    theta = model.detent*np.pi/12
    R = rotation(theta)
    impulse = 1.85*(R-rotation(last*np.pi/12))[:, :, 0]
    v = s['vertex']
    return dict(s, vertex=v//24*24+(v+model.detent[:, None])%24,
                basis=p.basis(p.ANGLE+theta[:, None]), response=s['response']@R.transpose(0, 2, 1),
                impulse=impulse, lateral=lateral, info=info)


def prediction(model, s):''')
s=s.replace('    m[:, 28:] += (1-a', "    m[:, 28:] += s['impulse'] + (1-a")
s=s.replace('''    h[:, :, :20] = (np.eye(4)[:, :, None]*p.H[:, None, None, :]).reshape(48, 20)
    h[:, :, 28:] = h[:, :, :20] @ s['response']''','''    nominal = (np.eye(4)[:, :, None]*p.H[:, None, None, :]).reshape(48, 20)
    h[:, :, :20] = (np.eye(4)[:, :, None]*s['basis'][:, :, None, None, :]).reshape(-1, 48, 20)
    h[:, :, 28:] = nominal @ s['response']''')
s=s.replace('    h = observation_matrix(s)', '    s = register(model, s)\n    h = observation_matrix(s)')
s=s.replace('    correction = 0.', '''    prior[:, 25:27, 25:27] += s['info']
    natural[:, 25:27] += (s['info'] @ s['lateral'][..., None])[..., 0]
    state = np.linalg.solve(prior, natural[..., None])[..., 0]
    correction = 0.''')
(t/'solution/inverse.inc').write_text(s)
