from pathlib import Path
import hashlib
def edit(file, start, end, body):
 p=Path(file)
 s=p.read_text()
 i=s.index(start)
 j=s.index(end,i) if end else len(s)
 p.write_text(s[:i]+body+s[j:])
reader='environment/codec/reader.py'
edit(reader,'def peak_hold',None,'''def peak_hold(v):
    """Peak, exchange compartment and accumulated exposure per trajectory."""
    peak = lag = trapped = torch.zeros_like(v[0, :, 3])
    out = []
    for p, frame in enumerate(v):
        delta = frame[:, 3] - v[0, :, 3]
        peak = torch.where(delta > peak, delta, peak)
        if p:
            retain = (0., .55, .40, .15)[p]
            lag = retain * lag + (1-retain) * torch.relu(delta)
            load = (0., 3., 5., 9.)[p] * lag
            trapped = (trapped + load) / (1 + load)
        key = frame[:, 3] + 1.4*peak + .4*trapped
        out.append(torch.cat((frame[:, :3], key[:, None], frame[:, 4:6],
                              trapped[:, None], frame[:, 7:]), dim=1))
    return torch.stack(out)
''')
h='tests/hidden_reference.py'
edit(h,'def ref_peak_hold','def ref_series_pack','''def ref_peak_hold(v: torch.Tensor) -> torch.Tensor:
    base = v[0, :, 3]
    high = pool = base.new_zeros(base.shape)
    available = torch.ones_like(base)
    out = []
    for phase, (fraction, duration) in enumerate([(0,0), (.45,3), (.6,5), (.85,9)]):
        excess = v[phase,:,3] - base
        high = torch.where(high >= excess, high, excess)
        pool = (1-fraction)*pool + fraction*excess.relu()
        available = available / (1 + duration*pool)
        bound = 1 - available
        frame = v[phase].clone()
        frame[:,3] += 1.4*high + .4*bound
        frame[:,6] = bound
        out.append(frame)
    return torch.stack(out)


''')
p=Path(h)
s=p.read_text().replace('410b38e3835a725c0a38fb8269caa3e5abe02a6be78854ddb8de9c627633b687',hashlib.sha256(Path(reader).read_bytes()).hexdigest()).replace('7 absolute','16 absolute').replace('    return errs\n\n\ndef compute_study','''    for p in (1,2,3):
        for c in range(3):
            compact = b_fine @ (v_fine[0,:,c]*(v_fine[p,:,3]-v_fine[0,:,3]))
            dense = (X[0,:,c]*(X[p,:,3]-X[0,:,3])).mean()
            errs[f"dipole_{p}_{c}"] = abs((compact-dense).item())
    return errs


def compute_study''').replace('[3, 7]', '[3, 6, 7]')
p.write_text(s)
p=Path('tests/hidden_phantoms.py')
s=p.read_text().replace('    rng = np.random.default_rng(seed)\n    sx', '    rng = np.random.default_rng([seed, 741235])\n    sx')
# Fixed scanner protocol, with randomly oriented oblique projections.
s=s.replace('    spacing = (float(s),', '''    # Uniform directional coverage in each octant. Two attenuation bands,
    # complemented by axis-aligned high-selectivity probes.
    from itertools import product
    M = 40
    spatial = np.array(list(product([-1.,1.], repeat=3)))
    basis, _ = np.linalg.qr(np.eye(3) + rng.normal(0,.12,(3,3)))
    q = np.vstack([np.c_[spatial @ basis * rad,np.full(8,band)]
                   for rad,band in [(.39,-.73),(.39,.73),(.65,-1.32),(.65,1.32)]]
                  + [np.diag([1.5,1.5,1.5,2.1])*sign for sign in (-1,1)])
    q *= rng.uniform(.96,1.04,(M,1))
    q = torch.from_numpy(q)
    gate = np.array([[.42,.32,.26],[.64,.25,.11],[.75,.18,.07]])
    if regime == "multiscale_gate_skew":
        gate = np.array([[.31,.39,.30],[.49,.34,.17],[.64,.24,.12]])
    mix = np.repeat(gate,[16,16,8],axis=0)*rng.uniform(.90,1.1,(M,3))
    g = torch.from_numpy(mix / mix.sum(1,keepdims=True))
    spacing = (float(s),''')
p.write_text(s)
