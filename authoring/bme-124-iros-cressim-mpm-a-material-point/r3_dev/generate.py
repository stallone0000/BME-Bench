import os, math as m, random, subprocess, json

lo = [1]*4 + [.10]*2 + [1.18]*2 + [.025]*2 + [.012]*2
hi = [4]*4 + [.72]*2 + [1.98]*2 + [.36]*2 + [.058]*2

def line(a):
    return ' '.join(map(str, a)) + '\n'

def rodrigues(rx, ry, rz):
    th = m.sqrt(rx*rx + ry*ry + rz*rz)
    if th < 1e-12:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    kx, ky, kz = rx/th, ry/th, rz/th
    c, s = m.cos(th), m.sin(th)
    v = 1.0 - c
    return [
        [c + kx*kx*v,    kx*ky*v - kz*s, kx*kz*v + ky*s],
        [ky*kx*v + kz*s, c + ky*ky*v,    ky*kz*v - kx*s],
        [kz*kx*v - ky*s, kz*ky*v + kx*s, c + kz*kz*v],
    ]

def matvec(Q, v):
    return [
        Q[0][0]*v[0] + Q[0][1]*v[1] + Q[0][2]*v[2],
        Q[1][0]*v[0] + Q[1][1]*v[1] + Q[1][2]*v[2],
        Q[2][0]*v[0] + Q[2][1]*v[1] + Q[2][2]*v[2],
    ]

def cross(a, b):
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]

def drive(replay, g, i, T, h, tau, seeds, protocol, R, U):
    n = ([36, 44, 53, 62, 71, 80][g] if replay else T)
    dt = (.046 + .004*g if replay else .074)
    text = line([512, 24, n, h, dt, tau]) + seeds
    for k in range(n):
        u = 2*m.pi*k/n
        y = 7.5 + .8*m.sin(2*u + i) + .21*m.sin(11*u)
        x = 7.4 + .8*m.cos(3*u) + .18*m.cos(9*u)
        z = 7.6 + .85*m.sin(u + .4*i)
        if replay:
            x, y = 15 - y, 15 - x
        for j, center in enumerate(([x - 3.15, y, z], [x, 15 - y, z])):
            mass = (15 + 5*g if replay else 47 + 6*m.sin(u + j))
            inertia = (88 + 29*g if replay else 420)
            def twist(speed):
                a = [(protocol if replay else R).uniform(-1, 1) + .45*m.sin(u*(2+c) + i + 2*j + c) for c in range(3)]
                if replay:
                    speed *= U(.98, 1.02)
                return [speed*v/max(.85, m.hypot(*a)) for v in a]
            text += line([*(v*h for v in center), mass, inertia, inertia*1.2, inertia*.9,
                          *twist(.77 if replay else 1.01), *twist(.16 if replay else .22)])
        text += line([3.15*h, -1.34, 1.34])
        a = .23*m.sin(u) + (.74 if replay else .12*g)
        for l in range(-2, 3):
            text += line([(x + 1.94*l*m.cos(a))*h, (15 - y + .32*m.sin(l + u))*h, (z + 1.94*l*m.sin(a))*h])
    return text

def run_bench(bench, program, p, idx):
    x = list(map(float, subprocess.check_output([bench], input=(program + line(p)).encode()).split()))
    assert .65 <= x[0] <= x[1] <= 1.45, (idx, x[:2])
    return x

def acquire(raw, optical, T, r, i, bank, phase, R, U, G):
    sigma = ([.00027]*3 + [.00096]*3)*2 + [.000095]*72
    sigma = [s*(.8 + .12*r) for s in sigma]

    # Uncalibrated 6-axis wrist F/T mounting per tool: (g_j, Q_j in SO(3), lever arm c_j)
    wrist = []
    for j in range(2):
        # Ensure non-trivial rotation and gain
        gj = U(.82, 1.22)
        while abs(gj - 1.0) < 0.05:
            gj = U(.82, 1.22)
        th = [U(-.26, .26) for _ in range(3)]
        while m.hypot(*th) < 0.12:
            th = [U(-.26, .26) for _ in range(3)]
        Qj = rodrigues(*th)
        cj = [U(-1.8, 1.8) for _ in range(3)]
        wrist.append((gj, Qj, cj, th))

    # Uncalibrated optical camera orientation Q_opt in SO(3)
    th_opt = [U(-.11, .11) for _ in range(3)]
    while m.hypot(*th_opt) < 0.05:
        th_opt = [U(-.11, .11) for _ in range(3)]
    Q_opt = rodrigues(*th_opt)

    rows = [[0.0]*84 for _ in range(T+1)]
    for k in range(T):
        # Transform reaction wrenches into uncalibrated wrist sensor frames
        for j in range(2):
            gj, Qj, cj, _ = wrist[j]
            P = raw[2 + 84*k + 6*j : 2 + 84*k + 6*j + 3]
            L = raw[2 + 84*k + 6*j + 3 : 2 + 84*k + 6*j + 6]
            cxP = cross(cj, P)
            Lshift = [L[c] - cxP[c] for c in range(3)]
            Ps = [gj * v for v in matvec(Qj, P)]
            Ls = [gj * v for v in matvec(Qj, Lshift)]
            rows[k][6*j : 6*j+3] = Ps
            rows[k][6*j+3 : 6*j+6] = Ls
        # Transform optical marker velocities into uncalibrated camera frame
        for mk in range(24):
            v = optical[2 + 84*k + 12 + 3*mk : 2 + 84*k + 12 + 3*mk + 3]
            rows[k][12 + 3*mk : 12 + 3*mk + 3] = matvec(Q_opt, v)

    # 3-state switching bandwidth filter on reaction channels (commutes with static linear wrist transform)
    rhos = [.08, .34, .64]
    for t, b in enumerate(bank):
        rho = rhos[b]
        for c in range(12):
            rows[t][c] = (1.0 - rho)*rows[t][c] + rho*rows[t-1][c]

    def mix(t, c, f):
        return (1.0 - f)*rows[t][c] + f*rows[t-1][c]

    data = [[-999]*84 for _ in range(T)]
    # Independent delays in [-2, 2] subject to full exposure coverage (edges can be covered by the other tool!)
    # Require d0 <= 0 or d1 <= 0 (so t=0 is covered), and d0 >= 0 or d1 >= 0 (so t=T-1 is covered),
    # i.e. d0*d1 <= 0 (opposite signs or one zero), still NOT constrained to d0 + d1 == 0!
    delay_pairs = [(a, b) for a in range(-2, 3) for b in range(-2, 3) if a*b <= 0]
    d0, d1 = R.choice(delay_pairs)
    delays = [d0, d1]

    # Contiguous gap of 3..7 samples per tool, allowed to touch edges k=0 or k=T-1,
    # as long as every exposure t in [0, T-1] is covered by at least one tool!
    for attempt in range(200):
        good = []
        len0 = R.randint(3, 7)
        # Exposures t not covered by tool 1 due to delay d1 MUST remain covered by tool 0
        must0 = {t for t in range(T) if not (0 <= t + d1 < T)}
        valid_starts0 = [s for s in range(0, T - len0 + 1)
                         if all(not (s <= t + d0 < s + len0) for t in must0)]
        if not valid_starts0:
            continue
        start0 = R.choice(valid_starts0)
        g0 = {t for t in range(T) if 0 <= t + d0 < T and not (start0 <= t + d0 < start0 + len0)}
        len1 = R.randint(3, 7)
        must1 = set(range(T)) - g0
        valid_starts1 = [s for s in range(0, T - len1 + 1)
                         if all(0 <= t + d1 < T and not (s <= t + d1 < s + len1) for t in must1)]
        if not valid_starts1:
            continue
        start1 = R.choice(valid_starts1)
        g1 = {t for t in range(T) if 0 <= t + d1 < T and not (start1 <= t + d1 < start1 + len1)}
        if len(g0 | g1) == T and len(g0 & g1) >= 2*(11 + r):
            good = [g0, g1]
            break
    assert len(good) == 2, f"failed gap gen for spec {i}"

    # Random fault count per tool in [7+r, 11+r]
    bad = set()
    fault_counts = []
    for j, d in enumerate(delays):
        channels = range(6*j, 6*j + 6)
        drift = [(U(-7, 7), U(-6, 6)) for _ in channels]
        nfault = R.randint(7 + r, 11 + r)
        fault_counts.append(nfault)
        rank = sorted(((U(.5, 1.5)*m.hypot(*(mix(t, c, phase[t])/sigma[c] for c in channels)), t)
                       for t in sorted((good[0] & good[1]) - bad)), reverse=True)
        assert len(rank) >= nfault
        chosen = {t for _, t in rank[:nfault]}
        bad.update(chosen)
        for t in sorted(good[j]):
            k = t + d
            corrupt = t in chosen
            f, gain, scale = (.5 - phase[t], U(.97, .996), U(8, 16)) if corrupt else (phase[t], 1.0, 0.0)
            for c, (a, b) in zip(channels, drift):
                data[k][c] = gain*mix(t, c, f) + sigma[c]*(a + b*(2*k/(T-1) - 1) + G() + scale*G())

    offset = [0.0]*3
    for k in range(T):
        offset = [.65*v + (4 + 3*(i//4))*G() for v in offset]
        locked = set(R.sample(range(24), 5 + i//4))
        for j in R.sample(range(24), 9 - (k + i) % 5):
            gain, scale = (U(.2, .65), U(6, 21)) if j in locked else (1.0, 0.0)
            for l in range(3):
                c = 12 + 3*j + l
                v = gain*mix(k, c, phase[k]) + sigma[c]*(offset[l] + G() + scale*G())
                data[k][c] = (v + .004) % .008 - .004

    meta = dict(delays=delays, fault_counts=fault_counts,
                wrist_g=[w[0] for w in wrist], wrist_th=[w[3] for w in wrist], wrist_c=[w[2] for w in wrist],
                opt_th=th_opt)
    return line(sigma) + ''.join(map(line, data)), meta

def main():
    bench = os.getenv('BENCH', './bench')
    out_dir = os.getenv('OUT', '/out')
    os.makedirs(out_dir, exist_ok=True)
    panel_seed = int(os.getenv('PANEL_SEED', '5160293'))
    for i in range(12):
        protocol = random.Random(761248 + i)
        R = random.Random(panel_seed + i)
        U = R.uniform
        def G(): return R.gauss(0, 1)
        T = 48 + 4*(i//4)
        r = i % 4
        g = i % 6
        h = 1.38 + .04*g
        tau = [.24, .38, .55, .73, .92, 1.12][g]
        seedrows = []
        groups = [[] for _ in range(4)]
        for idx in range(512):
            q = [idx % 8, idx // 8 % 8, idx // 64]
            region = q[g % 3] // 2
            groups[region].append(idx)
            volume = h**3 * protocol.uniform(.92, 1.08) * U(.995, 1.005)
            seedrows.append(line([*((4 + c + protocol.uniform(-.17, .17) + U(-.006, .006))*h for c in q), volume, volume, region]))
        seeds = ''.join(seedrows) + line(sum([protocol.sample(group, 6) for group in groups], []))

        # Keep target comfortably inside [0.22, 0.78] so continuous clamp shift stays inside [0, 1]
        target = [a + (b - a)*(protocol.uniform(.22, .78) + U(-.008, .008)) for a, b in zip(lo, hi)]
        factor = .82 + .075*(i % 6)
        # Tight reseating uncertainty: 0.0075 (tissue), 0.0038 (interface)
        optical = [v + protocol.choice([-1, 1])*factor*(b - a)*(.0075 if c < 6 else .0038)
                   for c, (v, a, b) in enumerate(zip(target, lo, hi))]
        # Continuous unknown preload shift (O - R): no discrete known step!
        cal = []
        for c, (v, a, b) in enumerate(zip(optical, lo, hi)):
            mag = U(.030, .115) if c < 6 else U(.012, .045)
            sgn = R.choice([-1, 1])
            cand = v + sgn*(b - a)*mag
            if not (a <= cand <= b):
                cand = v - sgn*(b - a)*mag
            cal.append(cand)
        assert all(a <= v <= b for p in (target, optical, cal) for a, v, b in zip(lo, p, hi))

        phase = [U(.02, .48) for _ in range(T)]
        # 3-state switching bandwidth schedule bank[t] in {0, 1, 2}, run lengths 3..7
        bank = []
        b = R.randrange(3)
        while len(bank) < T:
            choices = [n for n in range(3, 8) if T - len(bank) - n not in (1, 2) and len(bank) + n <= T]
            n = R.choice(choices)
            bank.extend([b]*n)
            b = R.choice([s for s in range(3) if s != b])

        replay_prog = drive(True, g, i, T, h, tau, seeds, protocol, R, U)
        fit_prog = drive(False, g, i, T, h, tau, seeds, protocol, R, U)
        raw_cal = run_bench(bench, fit_prog, cal, i)
        raw_opt = run_bench(bench, fit_prog, optical, i)
        acq_text, meta = acquire(raw_cal, raw_opt, T, r, i, bank, phase, R, U, G)
        fit_full = fit_prog + acq_text
        mid = run_bench(bench, replay_prog, [(a + b)/2 for a, b in zip(lo, hi)], i)
        truth = run_bench(bench, replay_prog, target, i)
        print(f"spec {i:2d}: T={T} d={meta['delays']} nf={meta['fault_counts']} J=[{truth[0]:.4f},{truth[1]:.4f}]", flush=True)
        with open(os.path.join(out_dir, f'{i}.json'), 'w') as f:
            json.dump(dict(fit=fit_full, replay=replay_prog, mid=mid, truth=truth,
                           phase=phase, bank=bank, target=target, cal=cal, optical=optical, meta=meta),
                      f, allow_nan=False)

if __name__ == '__main__':
    main()
