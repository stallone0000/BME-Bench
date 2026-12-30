from pathlib import Path
s=(Path(__file__).parent/'old.py').read_text()
def rep(a,b):
    global s
    assert a in s,a
    s=s.replace(a,b)
def section(a,b,c):
    global s
    i=s.index(a)
    s=s[:i]+c+s[s.index(b,i):]
rep('Independent blind verifier','Acquisition and scoring harness')
rep('BASE_SEED = 8421000','BASE_SEED = 20381700')
rep('CLIPS_PER_REGIME = 28','CLIPS_PER_REGIME = 64')
section('    blend =','    px =','')
section('    tt = t_idx','def apply_Se_static','''    def sample(t):
        return (
            wx0 * wy0 * wz0 * field_dhwt[x0, y0, z0, t]
            + wx0 * wy0 * wz1 * field_dhwt[x0, y0, z1, t]
            + wx0 * wy1 * wz0 * field_dhwt[x0, y1, z0, t]
            + wx0 * wy1 * wz1 * field_dhwt[x0, y1, z1, t]
            + wx1 * wy0 * wz0 * field_dhwt[x1, y0, z0, t]
            + wx1 * wy0 * wz1 * field_dhwt[x1, y0, z1, t]
            + wx1 * wy1 * wz0 * field_dhwt[x1, y1, z0, t]
            + wx1 * wy1 * wz1 * field_dhwt[x1, y1, z1, t]
        )
    return (1 - wt) * sample(t_idx) + wt * sample(t_prev)


''')
section('    dims = [1, *((n + s - 1) // s * s for n, s in zip(grid, (2, 2, 2, 4)))]\n    mask_voxel','        mask_voxel[e]', '''    mask_voxel = np.ones((E, D, H, W, T), dtype=bool)
    # One trailing four-frame window per arrival. No wrap in physical time.
    for e in range(E):
        ye = torch.from_numpy(np.ascontiguousarray(y_clean[e])).unsqueeze(0).unsqueeze(0)
        patches = vol.patchify(ye)[0]
        times = np.maximum(np.arange(T)[:, None] + np.arange(-3, 1), 0)
        batch = patches[..., times, :].permute(3, 0, 1, 2, 4, 5).contiguous()
        layer = get_window_block(wb_cls, (*map(int, shift[e, :3]), 0))
        win, dims = layer.forward_part1(batch / 20.0)
        surv = layer.survival(win)
        restored = layer.restore(surv[..., None], dims, (*grid[:3], 4))[..., -1, 0]
        score = restored.numpy().transpose(1, 2, 3, 0)
        score = score + rng.normal(0.0, 0.025, size=score.shape)
        thresh = np.quantile(score, 1.0 - keep_frac, axis=(0, 1, 2), keepdims=True)
        keep_patch = score >= thresh
''')
section('    return [\n        ("R01_', 'def generate_clip', '''    return [
        ("R01_excitation_switch", "spin_history", cfg(rf_depth=0.17, n_jerks=3, n_nav_glitches=2)),
        ("R02_leakage", "slice_leakage", cfg(mix_bias=0.65, timing_max=0.72, n_echo_transients=2)),
        ("R03_jerk_and_hold", "motion_telemetry", cfg(mot_sd=0.57, n_jerks=4,
            n_nav_glitches=4, nav_drift_scale=0.48, b0_motion_sd=0.53)),
        ("R04_receive_reset", "readout_failure", cfg(drift_scale=0.85,
            spike_prob=0.065, n_echo_transients=4, J_min=3, J_max=4)),
        ("R05_packet_loss", "coverage", cfg(keep_frac=0.59, n_frame_gaps=1,
            spatial_hole=True, full_slice_drop=True, tau_range=(2.2,3.2))),
        ("R06_combined", "coupled", cfg(n_jerks=3, n_nav_glitches=3,
            b0_scale=0.28, R_min=3, R_max=4, timing_max=0.70, mix_bias=0.15,
            rf_depth=0.14, n_echo_transients=3, spike_prob=0.045, drift_scale=0.78)),
    ]


def excitation(rng, cfg, delta, tr, W, U):
    T = len(delta)
    t1 = rng.uniform(1.25, 2.15, W)
    z = np.arange(W)
    # Spatial transmit profile, scanner retuning and imperfect RF gain.
    epoch = np.arange(T) // max(3, T // 3)
    phase = rng.uniform(-np.pi, np.pi, epoch.max()+1)[epoch]
    depth = cfg.get("rf_depth", 0.11)
    flip = 0.85 + depth * np.cos(2.5*z[:, None] + phase) + 0.055*np.sin(1.4*np.arange(T))
    rf = np.array([np.ones(T), np.sign(np.cos(phase)), np.sin(np.arange(T)*0.33)])[:U] * 0.58
    gain = 1 + 0.12 * np.tanh(rng.normal(size=U) @ rf)
    E = np.exp(-tr/t1)
    m0 = (1-E)/(1-E*np.cos(0.85))
    m = m0.copy()
    spin = np.empty((W,T))
    for t, dz in enumerate(delta[:, 2]):
        a = gain[t] * np.interp(z-dz, z, flip[:, t])
        contrast = 100*np.log(m*np.sin(a)/(m0*np.sin(0.85)))
        spin[:,t] = np.interp(z+dz, z, contrast)
        m = 1-E + E*m*np.cos(a)
        assert np.all((m>0) & (m<=1))
    mix = rng.uniform(-1.9, -0.55, size=(3, epoch.max()+1))[:,epoch] + cfg.get("mix_bias", 0.0)
    leak = 0.35/(1+np.exp(-mix - 0.55*rng.normal(size=(3,1))))
    return t1, flip, rf, mix, spin, leak


''')
rep('shape1=(8, 8, 8), T1=26','shape1=(8, 8, 6), T1=26')
rep('K_min=8, K_max=11','K_min=9, K_max=10')
section('    order = np.concatenate', '    maps = np.zeros', '''    timing = np.tile(np.linspace(0.0, timing_max, W//2, endpoint=False), 2)

''')
rep('    F_true = np.empty','    t1, flip, rf, mix, spin, leak = excitation(rng, cfg, delta_true, tr, W, U)\n    F_true = np.empty')
rep('        C_true[e] = (Se_A - anat[..., None]) + 100.0 * np.log(J_det[e]) + F_true[e]', '''        source = np.exp((Se_A + F_true[e] + spin[None,None]) / 100) * J_det[e]
        paired = np.roll(source, (H//2, W//2), (1,2))
        mixed = source + leak[e] * (paired-source)
        assert np.allclose(mixed + np.roll(mixed, (H//2, W//2), (1,2)),
                           source + paired, atol=1e-12, rtol=1e-12)
        C_true[e] = 100*np.log(mixed) - anat[..., None]''')
rep('        timing=timing,','        timing=timing, t1=t1, flip=flip, rf=rf, mix=mix,')
rep('    pkt4["timing"][-1] = 0.98','    pkt4["timing"][[2,5]] = 0.98')
rep('    ym4[0, 2, 3, 4, 3]', '    ym4[0, 2:4, 2:4, 4:6, 3] = 0.0\n    ym4[0, 2, 3, 4, 3]')
rep('    return clips','''    empty = {k: v.copy() for k, v in pkt1.items()}
    empty["tokens"].fill(np.nan)
    clips.append(("B05_empty_stream", empty))
    return clips''')
rep('strict_fixed_lag_causality','zero_lookahead')
section('        ("c0", regimes','    ]\n\n    in_dir', '''        ("c0", regimes[0][2], 0, 18, 8),
        ("c1", regimes[2][2], 1, 24, 11),
        ("c2", regimes[3][2], 0, 22, 0),
        ("c3", regimes[5][2], 1, 26, 15),
        ("c4", regimes[4][2], 1, 21, 12),
''')
rep('        fut_start = tc + 3','        fut_start = tc + 1')
section('        # 1. Joint future','        p_all["tokens"]', '''        p_all = {k: v.copy() for k, v in pkt.items()}
        ym_all = ym.copy()
        d,h,w = (int(x)//2 for x in pkt["shape"][:3])
        keep = rng_p.random((3,d,h,w,T_len-fut_start)) < 0.6
        for axis in (1,2,3):
            keep = np.repeat(keep, 2, axis=axis)
        ym_all[..., fut_start:] = np.where(
            keep, rng_p.normal(0.0, 8.0, size=keep.shape), np.nan)
        for key, lo, hi in (("flip",0.62,1.08),("rf",-1,1),("mix",-2,1)):
            p_all[key][:, fut_start:] = rng_p.uniform(lo, hi, p_all[key][:, fut_start:].shape)
        p_rf = {k: v.copy() for k,v in pkt.items()}
        for key in ("flip","rf","mix"):
            p_rf[key] = p_all[key].copy()
        np.savez(in_dir / f"{tag}_fut_rf.npz", **p_rf)
''')
section('        # 5. Prefix','        p_tr =', '''        if fut_start < 8:
            continue
        T_tr = fut_start
''')
rep('        p_tr["delta"]', '        for key in ("flip","rf","mix"):\n            p_tr[key] = pkt[key][:, :T_tr].copy()\n        p_tr["delta"]')
rep('            ("prefix_truncation_mult4_T",','            ("future_excitation_and_leakage", all_tags, "fut_rf"),\n            ("prefix_truncation_mult4_T",')
rep('["c0", "c2"]','["c0", "c4"]')
rep('            "prefix_truncation_mult4_T",','            "future_excitation_and_leakage",\n            "prefix_truncation_mult4_T",')
rep('Strict L=2 fixed-lag','Strict zero-lookahead')
rep('336','384')
rep('12 regimes x 28 clips, 2 cohorts of 14 each','6 regimes x 64 clips, 2 cohorts of 32 each')
rep('14 clips in cohort 0, 14 clips in cohort 1','32 clips per cohort')
rep('12 regimes','6 regimes')
rep('timeout_sec=450.0','timeout_sec=1100.0')
rep('np.sort(te), 8.0, 55.0','np.sort(te), 8.0, 55.0')
rep('    regimes = make_regime_defs()\n    suite_in', '    regimes = make_regime_defs()\n    suite_in')
rep('    summary["pooled"] = pooled_means', '''    summary["pooled"] = pooled_means
    summary["outputs_sha256"] = hashlib.sha256(b"".join(
        hashlib.sha256(path.read_bytes()).digest() for path in sorted(suite_out.glob("*.npy"))
    )).hexdigest()''')
Path('tests/verify.py').write_text(s)
