from pathlib import Path
p=Path('tests/workloads.py')
s=p.read_text()
s=s[:s.index('REGIME_SPECS =')]+'''# Each run has new contact geometry, neural tuning and interference.
def regime(name, family, **changes):
    spec = dict(name=name, family=family, shift_range=(.25,1.1),
        n_coh=3, coh_amp=1.25, coh_var_ratio=6., coh_overlap=(.33,.62),
        broadband_epoch=1.1, broadband_drift=.25,
        noise_base=.123, noise_hetero=2.9, p_trans=.014, trans_amp=(4.5,9.),
        p_drop=.09, cal_vox_noise=.125, cal_common=.36, cal_p_out=.075,
        cal_out_amp=(1.25,2.65), hrf_spread=1., atlas_overlap=1.,
        quiet_prob=.22, coh_split_shift=False, rotation=(.35,.95),
        transfer=(.21,.39), adaptation=(3.,10.))
    spec.update(changes)
    return spec


REGIME_SPECS = [
    regime("R01_retuning","montage",shift_range=(.85,1.25),rotation=(.65,1.)),
    regime("R02_burst_overlap","montage",n_coh=4,coh_var_ratio=9.,
           coh_amp=1.5,coh_overlap=(.4,.67),coh_split_shift=True),
    regime("R03_contact","montage",p_drop=.18,noise_hetero=3.8,p_trans=.026),
    regime("R04_drainage","vascular",transfer=(.32,.41),atlas_overlap=1.19,
           hrf_spread=1.35,quiet_prob=.29),
    regime("R05_adaptation","vascular",adaptation=(8.,13.),cal_p_out=.14,
           cal_common=.86,cal_vox_noise=.16),
    regime("R06_compound","combined",n_coh=4,coh_split_shift=True,p_drop=.14,
           p_trans=.021,hrf_spread=1.25,cal_p_out=.105,atlas_overlap=1.1,
           rotation=(.7,1.),transfer=(.28,.4),adaptation=(6.,12.)),
]


'''+s[s.index('def _make_geometry'):]
s=s.replace('region_angles, shift_range, overlap_factor','region_angles, overlap_factor')
s=s[:s.index('    lo, hi = shift_range')]+'''    return lead.astype(np.float32), spectra.astype(np.float32), mu, sigma


'''+s[s.index('def _make_modulations'):]
s=s.replace('seed_tag=2026071','seed_tag=169451823')
s=s.replace('lead, spectra, spectra_actual, deltas','lead, spectra, mu, sigma').replace('rng, region_angles, spec["shift_range"],','rng, region_angles,')
s=s[:s.index('    B = np.einsum')]+'''    # Local refractory response followed by conservative drainage between territories.
    history = rng.integers(4, 8)
    fatigue = rng.uniform(*spec["adaptation"])
    drive = np.einsum("nrt,rt->nr", R_clean, W)
    drive /= np.sqrt(1 + fatigue * np.mean(R_clean[:, :, :history]**2, axis=2))
    fraction = rng.uniform(*spec["transfer"], 6)
    dest = (np.arange(6) + rng.choice([-1, 1], 6)) % 6
    transfer = np.diag(1 - fraction)
    transfer[dest, np.arange(6)] = fraction
    B = drive @ transfer.T
    scale = min(1., 3.8 / np.max(abs(B)))
    B *= scale
    assert np.allclose(B.sum(1), scale * drive.sum(1))
    V_clean = volumes_fn(B, basis.astype(np.float64))

    power = np.empty((N,16,12,10))
    for run in np.array_split(np.arange(N), 3):
        shift = rng.uniform(*spec["rotation"]) * rng.choice([-1, 1])
        field = (1-abs(shift))*lead.astype(float) + abs(shift)*np.roll(lead.astype(float),int(np.sign(shift)),axis=0)
        delta = rng.uniform(*spec["shift_range"], 6) * rng.choice([-1,1],6)
        actual = np.exp(-.5*((np.arange(12)-mu[:,None]-delta[:,None])/sigma[:,None])**2)
        atoms, C = _make_coherent_emissions(rng, field, actual, len(run), spec)
        power[run] = (np.einsum("nrt,er,rf->neft", A[run], field, actual)
                      + np.einsum("nkt,kef->neft", C, atoms))

'''+s[s.index('    b_static ='):]
p.write_text(s)
