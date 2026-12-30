def thermal_parameters(rng, axis, regime):
    # Eight local averages on a thermometry ring, and measured servo gains.
    centers = -axis[::2] * rng.uniform(2.3, 3.6, (8, 1))
    windows = np.exp(-np.sum((DISP[None] - centers[:, None])**2, axis=2) / 3.1)
    windows /= windows.sum(axis=1, keepdims=True)
    gain = rng.normal(size=(32, 8))
    gain[:16] -= gain[:16].mean(0)
    gain[:16] *= 0.061
    gain[16:] *= 0.040
    capacity = rng.uniform(0.80, 1.20, (12,)*3)
    conductance = rng.uniform(0.025, 0.090, (3,12,12,12))
    for d in range(3):
        np.moveaxis(conductance[d], d, 0)[-1] = 0.
    absorption = rng.uniform(0.6, 1.4, (12,)*3)
    retain = rng.uniform(0.94, 0.98) if regime == "Memory" else rng.uniform(0.75, 0.92)
    return dict(capacity=capacity, conductance=conductance, absorption=absorption,
                retain=np.array(retain), windows=windows, gain=gain)


def heat_update(ep0, packet, field, temp):
    # Reference in energy coordinates. Interior faces exchange equal and opposite flux.
    C = ep0["capacity"]
    energy = C * temp + ep0["absorption"] * np.einsum("bq,bqijk->ijk", packet["dwell"], field**2)
    total = energy.sum()
    for _ in range(3):
        theta = energy / C
        for axis, faces in enumerate(ep0["conductance"]):
            move = faces * (np.roll(theta, -1, axis=axis) - theta)
            energy += move - np.roll(move, 1, axis=axis)
    assert np.isclose(energy.sum(), total, rtol=1e-12, atol=1e-12)
    return ep0["retain"] * energy / C


def sequence(rng, ep0, K, regime, rand_weights, rho, beta, sd, lag, N, ms, X0):
    H, shocks = ep0["response"], ep0["shocks"]
    z, c = np.zeros(8), np.zeros(8)
    temp = np.zeros((12,)*3)
    grid = np.linspace(0., 1., N)
    d0 = X0[:16]
    # A fixed plan has uncertain steering. No access to future pad motion.
    plan = d0 + rng.normal(0, 0.33, 16)
    for e in range(9):
        tilt = ep0["gain"] @ np.tanh(ep0["windows"] @ temp.ravel() / .55)
        packet = ep0 if not e else {"epoch": np.array(e, dtype=np.int64)}
        if e:
            old_z, old_c = z, c
            while True:
                jump = 0. if rng.random() < .55 else shocks[rng.integers(8)]
                z = rho * old_z + jump + rng.normal(0., sd, 8)
                c = beta * old_c + (1. - beta) * z
                X = X0 + tilt + H @ np.r_[z, c]
                if np.max(np.abs(X[:16])) <= 7 and X[16:].min() >= -1.5 and X[16:].max() <= .95:
                    break
            # New optical head orientation, with absolute piston lost at each scan.
            rot = np.linalg.qr(rng.standard_normal((8, 8)))[0]
            bridge = np.column_stack((rot, .32 * np.linalg.qr(rng.standard_normal((8, 8)))[0]))
            pitch = rng.uniform(.155, .190)
            osd = rng.uniform(.006, .008)
            optical = bridge @ np.r_[z,c] + rng.uniform(0., pitch) + rng.normal(0., osd, 8)
            fringe = 2*np.pi*((optical / pitch + .5) % 1. - .5)
            mv = rng.choice(CENTRAL_VOX, size=3)
            mon = rand_weights((3,N,16))
            # Interleave phase-steered and incoherent patterns.
            for b,f in enumerate(F_MHZ):
                steer = ep0["axis"] @ DISP[mv[b]] / 1.5 + plan
                mon[b, ::4] = np.abs(mon[b, ::4]) * np.exp(-2j*np.pi*f*steer + 1j*rng.normal(0,.38,mon[b,::4].shape))
            if regime == "Shadow":
                frac = np.clip((grid-.18)/.82, 0, 1)**rng.uniform(1.05,1.35)
            else:
                frac = grid**rng.uniform(.68,1.12)
            frac *= rng.uniform(.76,.90)
            zscan = old_z + frac[:,None]*(z-old_z)
            cscan = old_c + frac[:,None]**2*(c-old_c)
            transit = X0 + tilt + np.column_stack((zscan, cscan)) @ H.T
            trace = np.empty((3,N))
            for b,f in enumerate(F_MHZ):
                g = np.exp(f*(transit[:,16:]/.4 + 2j*np.pi*transit[:,:16]))
                env = np.abs(np.sum(g * mon[b] * K[b,mv[b]], axis=1))
                prev = 0.
                for l in range(N):
                    prev = lag*prev + (1-lag)*env[l]
                    env[l] = prev
                y = np.roll(env, -rng.integers(N))
                y += rng.uniform(-.024,.024) + rng.uniform(-.019,.019)*(2*grid-1)
                y += rng.normal(0.,ms[b],N)
                y[(rng.integers(N)+np.arange(2))%N] += rng.choice([-1.,1.],2)*rng.uniform(.045,.14,2)
                trace[b] = y
            packet.update(rho=np.array(rho), beta=np.array(beta), sd=np.array(sd), lag=np.array(lag),
                          monitor=mon, mv=mv, fraction=frac, trace=trace, ms=ms,
                          bridge=bridge, pitch=np.array(pitch), osd=np.array(osd), fringe=fringe)
        else:
            X = X0
        targets = rng.uniform(-3., 3., (3,4,3))
        steer = targets @ ep0["axis"].T / 1.5 + plan
        drive = np.abs(rand_weights((3,4,16))) * np.exp(-2j*np.pi*F_MHZ[:,None,None]*steer + 1j*rng.normal(0,.4,(3,4,16)))
        packet.update(drive=drive, dwell=rng.uniform(.35,1.05,(3,4)) * F_MHZ[:,None]/.4)
        truth = ref_compound(K,drive,X[:16],X[16:])
        temp = heat_update(ep0,packet,truth,temp)
        yield packet, X, truth, temp


