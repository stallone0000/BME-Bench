import os,pathlib
t=pathlib.Path(os.environ["t"])
p=t/'tests/evaluate.py'
s=(t.parents[1]/'easy-pool'/(t.name+'__round-0')/'tests/evaluate.py').read_text()
def sub(a,b,x):
 global s
 i=s.index(a)
 s=s[:i]+x+s[s.index(b,i):]
sub("CEILINGS_POOLED =", "MAX_RSS_KIB",'''SUITE_SEED = 440978
RECORDINGS = 12
AXES = ("waveform", "local_contrast", "amplitude", "innovation", "conformity", "outage_brier")
CEILINGS_POOLED = dict(zip(AXES, [20, 10, 12, .6, .3, .4]))
LIMITS = [[21,11,13,.65,.32,.45]] * 4
''')
sub('    """12 distinct','def generate_recording', '''    base = dict(
        T=24, book_scale=6.8, scale_gains=[1.22, 1.38, 1.28, .78, .76],
        rot_strength=.13, quad_ratio=.30, centered=.85,
        global_diag=.79, global_shift=0, zone_peak=.83, zone_coupling="root_plus_prev",
        peak_s2=.73, peak_s3=.69, peak_s4=.64, switch_diag=.73, switch_shift=0,
        pickup_amp=8., root_align=.52, spatial_tilt=False, ch_drop_rate=.12,
        sigma_lo=1.25, sigma_hi=2.0, outage_mode="rolling", vary_bank=True,
        vary_trans=False, hetero_sigma=True, shuffle_names=True,
        drift=.036, jump=.05, excitation=.14, spikes=.06, strength=16.,
    )
    def regime(name, family, **kwargs):
        return {**base, "name":name, "family":family, **kwargs}
    return [
        regime("R1_drift", "F4_contact_drift", drift=.065, jump=.025, excitation=.10),
        regime("R2_reseat", "F5_contact_steps", jump=.115, excitation=.19,
               spatial_tilt=True, switch_diag=.48, vary_trans=True),
        regime("R3_bursts", "F6_transients", spikes=.115, strength=18.,
               outage_mode="burst", zone_coupling="sticky_or_jump"),
        regime("R4_combined", "F7_combined", vary_trans=True, drift=.052, jump=.085,
               spikes=.09, excitation=.12, strength=19., spatial_tilt=True,
               outage_mode="rolling_with_m0", rot_strength=.22, switch_diag=.42),
    ]


def monitors(rng, bank, cfg, quiet):
    # Filtered artifact references with weak broadband excitation.
    q, _ = np.linalg.qr(rng.normal(size=(6, 3)))
    mix = cfg["strength"] * rng.uniform(.8, 1.2, size=(3, 1)) * q.T
    broad = rng.normal(size=(3, 200))
    broad -= (broad @ bank.T / 100) @ bank
    return mix @ bank + cfg["excitation"] * (0.08 if quiet else 1.) * broad


''')
s=s.replace('    r_prev = 0','''    gains = rng.normal(size=(90, 3))
    quiet = False
    r_prev = 0''')
s=s.replace('        u_t = int','''        if t:
            gains += rng.normal(scale=cfg["drift"], size=(90, 3))
            jump = rng.random(90) < cfg["jump"]
            gains[jump] = rng.normal(size=(jump.sum(), 3))
        quiet = rng.random() < (.58 if quiet else .28)
        aux = monitors(rng, bank, cfg, quiet)
        u_t = int''')
s=s.replace('            w_perp = w - ((w @ bank.T) * 0.01) @ bank\n            eeg = coeff_meas @ bank + w_perp','''            pops = rng.random((M, 200)) < cfg["spikes"]
            w[pops] += rng.normal(scale=95., size=pops.sum())
            eeg = coeff_meas @ bank + gains[present] @ aux + w''')
s=s.replace('            "names": names,','            "aux": aux,\n            "names": names,')
s=s.replace('specs[8]', 'specs[1]').replace('773000 + r_idx','SUITE_SEED + r_idx').replace('for rec_i in range(5):','for rec_i in range(RECORDINGS):').replace('len(regime_scores) == 12','len(regime_scores) == len(specs)').replace('        avg = {k:', '        CEILINGS_REGIME = dict(zip(AXES, LIMITS[r_idx]))\n        avg = {k:').replace('all 5 regime','all 6 regime')
s=s.replace('                tb = float(np.mean(np.sum((P_all - oh) ** 2, axis=-1)))','''                # Separate losses for unexpected local activation and preservation
                # of the usual parent-child pattern. Both use the same P.
                parent = REF_TOPO["parents"][4:]
                modal = np.stack([
                    f["local_p"][np.arange(138), x_true[t, parent]].argmax(-1)
                    for t, f in enumerate(frames)
                ])
                typical = x_true[:, 4:] == modal
                loss = np.sum((P_all[:, 4:] - oh[:, 4:]) ** 2, axis=-1)
''').replace('                    "token_brier": tb,','''                    "innovation": float(loss[~typical].mean()),
                    "conformity": float(loss[typical].mean()),''')
s=s.replace('12 independent clinical/physical telemetry regimes\n(5 recordings each)','four independent scalp telemetry regimes').replace('12 independent clinical/physical regimes','four independent telemetry regimes').replace('12 Independent Clinical/Physical Telemetry Regimes (5 recs each)','Telemetry regimes')
s=s.replace('specs[2], T=3','specs[2], T=3')
# Keep short physical probes consistent with the sensor model.
sub('        f_a, _ =','        m_a =','''        f_a, _ = generate_recording(rng_p, dict(specs[0], T=2, shuffle_names=False))
        f_b = [clone_frame(f_a[0])]
        f_b[0]["eeg"] = f_b[0]["eeg"] + 2.0 * f_b[0]["book"][2] @ f_b[0]["bank"]

''')
sub('        frames_e2, _ =','        m_e2 =','''        frames_e2, _ = generate_recording(rng_e2, dict(specs[3], T=3, ch_drop_rate=0.0,
                                                       outage_mode="burst", shuffle_names=False))
        f0 = frames_e2[0]
        for key in ("names", "eeg", "sigma"):
            f0[key] = f0[key][:1]
        f0["field"] = f0["field"][:, :1].copy()
        f1 = frames_e2[1]
        for key in ("names", "eeg", "sigma"):
            f1[key] = f1[key][::-1].copy()
        f1["field"] = f1["field"][:, ::-1].copy()
        f1["sigma"] = np.geomspace(.3, 25., 90)[:, None] * np.ones((1, 6))

''')
sub('        for t in range(3):\n            bk','        m_e3 =','''        for f in frames_e3:
            bk = make_bank(rng_e3, freqs=np.array([81, 89, 97]))
            for key in ("aux", "eeg"):
                f[key] += (f[key] @ f["bank"].T / 100) @ (bk - f["bank"])
            f["bank"] = bk
''')
sub('        rng_c_alt =','        m1 =','''        for f in frames_c2[3:]:
            f["eeg"] += f["book"][1] @ f["bank"]
''')
s=s.replace('timeout=60,','timeout=600,')
p.write_text(s)
