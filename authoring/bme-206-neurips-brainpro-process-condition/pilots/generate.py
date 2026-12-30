from pathlib import Path
p=Path('tests/grade.py')
s=p.read_text().replace('Independent blind hidden verifier','Streaming verifier').replace('SESSIONS_PER_REGIME = 28','MASTER_SEED = 72819154\nSESSIONS_PER_REGIME = 20').replace('5020600 +','MASTER_SEED +').replace('28 sessions = 336','20 sessions = 240').replace('336-session','240-session')
s=s.replace('    U_ext = np.zeros','''    # Crossbar selects a negative input for each buffered channel.
    # The motion bridge and residual polarization have distinct maps.
    L = .63 * A[:, [0, 4, 1]] + rng.normal(0., .30, (C, 3))
    P = .78 * A[:, [4, 0, 5]] + rng.normal(0., .33, (C, 3))
    route = np.empty((n_frames,C), dtype=np.int64)
    fraction = np.empty((n_frames,C))
    rate = np.empty((n_frames,C))
    vibration = np.empty(n_frames)
    slips = np.zeros((C, n_frames))
    strain = np.empty((C, n_frames))
    for j in range(n_frames):
        if j == 0 or rng.random() < .27:
            order = rng.permutation(C)
            neg = np.empty(C, dtype=np.int64)
            neg[order] = np.roll(order, 1)
            frac = rng.uniform(.6, 1., C) * (rng.random(C) < .84)
            speed = rng.uniform(.11,.44,C)
        route[j], fraction[j], rate[j] = neg, frac, speed
        vibration[j] = rng.uniform(9.,16.) if rng.random()<.32 else rng.uniform(3.,7.)
        kick = rng.normal(0., vibration[j], 3)
        strain[:,j] = L @ kick
        slips[:,j] = P @ kick
    decay = np.exp(-np.arange(20)/8.)
    U_ext = np.zeros''')
s=s.replace('U_ext[:, 2:] = X + r[None, :] + p_ext[2:][None, :]','U_ext[:, 2:] = X\n    bus = np.r_[0.,0.,r]+p_ext')
s=s.replace('    U_ext[:, :2] = p_ext[:2][None, :]','    # Both prehistory samples of the scalp signal are zero.')
s=s.replace('        b[:, j] = 0.999 * b[:, j - 1] + rng.normal(0.0, sigma_b, size=C)','''        prev = j - 1
        sl = slice(20*prev,20*j)
        drive = X[:,sl] - fraction[prev,:,None]*X[route[prev],sl] + r[sl]
        b[:,j] = ((1-rate[prev])*b[:,prev] - rate[prev]*drive.mean(1)
                  + slips[:,prev] + rng.normal(0.,sigma_b,C))''')
i=s.index('        for c in range(C):',s.index('# Clean digitized'))
k=s.index('    # Link startup',i)
s=s[:i]+'''        buf = U_ext[:, t0:t0+22]
        analog = buf - fraction[j,:,None]*buf[route[j]] + bus[t0:t0+22]
        lag = np.minimum(1, d[:,j].astype(int))
        f = (d[:,j]-lag)[:,None]
        sample = np.arange(2,22) - lag[:,None]
        rows = np.arange(C)[:,None]
        delayed = (1-f)*analog[rows,sample] + f*analog[rows,sample-1]
        V[:,t0:t0+20] = g[:,j,None]*(delayed+b[:,j,None]+strain[:,j,None]*decay)

'''+s[k:]
s=s.replace('        idx_t = np.arange(t0, t0 + 20) + 2\n','')
s=s.replace('    return {\n        "cue": cue,','''    from window import MaskedWindow
    with torch.no_grad():
        eeg = MaskedWindow().double()(torch.from_numpy(eeg[None]),
                    torch.from_numpy(~visible.reshape(1,-1)))[0].numpy()
    return {
        "front_end": (route, fraction, rate, L, P, vibration),
        "cue": cue,''')
s=s.replace('            modes = model.recover','''            neg, frac, speed, L, P, sd = sess["front_end"]
            params = (neg[j], frac[j], speed[j], L, P)
            # Only the current switching and inertial metadata leave the simulator.
            model.front_end = tuple(np.frombuffer(x.tobytes(),x.dtype).reshape(x.shape)
                                    for x in params) + (float(sd[j]),)
            front = model.front_end
            vis_f.flags.writeable = False
            modes = model.recover''')
s=s.replace('            if not np.array_equal(vis_f, vis_orig):','''            if (model.front_end is not front or not np.array_equal(idx.numpy(),sess["index"].numpy())
                    or not np.array_equal(reg.numpy(),sess["region"].numpy())
                    or not np.array_equal(eeg_f,sess["eeg"][:,sl])
                    or not np.array_equal(dyn_f,sess["dynamics"][:,:,sl])
                    or not np.array_equal(sigma_ro,sess["sigma"])
                    or not np.array_equal(fields_ro,fields)):
                return None, f"modified calibration or packet at frame {j}"
            if not np.array_equal(vis_f, vis_orig):''')
i=s.index('    m = sess["importance"]')
k=s.index('    C = A.shape',i)
s=s[:i]+'''    from window import brain_region_aware_reconstruction_loss
    loss_combined = float(brain_region_aware_reconstruction_loss(
        torch.from_numpy(sess["importance"]),torch.from_numpy(X_hat[None]),
        torch.from_numpy(sess["X"][None]),8.0))

'''+s[k:]
s=s.replace('reshape(C, 10, 200)','reshape(C, 25, 80)').replace('WALL_GUARD_SEC - 5.0','WALL_GUARD_SEC')
p.write_text(s)
