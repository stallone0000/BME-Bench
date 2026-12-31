def add_encoding(case, truth, ref, spec, rng):
    """Paired phantom channels. Encoding readout precedes tracker smoothing."""
    t = case['times']
    T = len(t)
    ed = case['ed'][:, :72].reshape(2, 6, 12, 3)
    f = case['fields'][:72].reshape(6, 12, 3, 8)
    clocks = truth['clocks']
    tau = t + clocks[:, :1] + clocks[:, 1:] * np.sin(2*np.pi*t)
    def motion(time):
        return np.einsum('sack,bkp,stp->tsbac', f, truth['Z'], ref.sample(case['bank'], time), optimize=True)

    exact = motion(tau)
    clean = spec is None
    if clean:
        case.update(phase=np.full_like(case['xyz'], np.nan),
                    axes=np.tile(np.eye(3), (6,1,1)), period=np.full((6,3), 4.))
        return

    # Frame sharing changes after a tracking restart. It affects only the contour stream.
    cut = rng.integers(3, T-2, size=6)
    late = (np.arange(T)[:, None] >= cut).astype(int)
    lag = rng.choice([-1., 1.], (2,6))*rng.uniform(.045,.085,(2,6))
    weight = rng.uniform(.16,.46,(2,6))
    mix = weight[late,np.arange(6)]
    blurred = motion(tau + lag[late,np.arange(6)].T)
    case['xyz'] += ((blurred-exact)*mix[...,None,None,None]).transpose(0,2,1,3,4).reshape(T,2,72,3)

    # Oblique displacement encoding with independent reference changes.
    rn = int(spec['name'][1:3])
    axes = np.linalg.qr(rng.normal(size=(6,3,3)))[0]
    period = rng.uniform(3.4 if rn in (3,11,12) else 4., 5., (6,3))
    phase = np.einsum('tsbac,sic->tsbai', exact, axes)
    cut = rng.integers(3, T-2, size=6)
    late = (np.arange(T)[:, None] >= cut).astype(int)
    polar = rng.choice([-1.,1.], (2,6))
    bias = rng.uniform(-.5,.5,(2,6,3))*period
    slopes = rng.normal(0., .48 if rn in (2,9,12) else .35, (6,2,3))
    ramp = np.einsum('bsac,sci->sbai', ed[...,:2]/[50.,28.], slopes)
    phase *= polar[late,np.arange(6),None,None,None]
    phase += bias[late,np.arange(6),None,None,:] + ramp
    sigma = rng.uniform(.14,.18) if rn != 12 else rng.uniform(.185,.215)
    phase += rng.normal(size=phase.shape)*sigma
    # Loss of coherent encoding, localized ghosts and phase fades.
    ghost = rng.random((T,6,1,1,1)) < (.11 if rn in (7,8,12) else .05)
    phase += ghost*rng.uniform(-.5,.5,(T,6,1,1,3))*period[:,None,None,:]
    bad = rng.random(phase.shape) < (.095 if rn in (8,12) else .055)
    phase[bad] += rng.uniform(-2.5,2.5,bad.sum())
    phase = 2*np.pi*((phase/period[:,None,None,:]+.5)%1-.5)
    fade = rng.uniform(.22,.36) if rn not in (10,12) else rng.uniform(.39,.46)
    lost = rng.random(phase.shape) < fade
    lost |= rng.random((T,6,2,1,1)) < .075
    phase[lost] = np.nan
    case.update(axes=axes, period=period, phase=phase.transpose(0,2,1,3,4).reshape(T,2,72,3))


