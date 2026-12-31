from pathlib import Path
p=Path('tests/generator.py')
s=p.read_text().replace('202612301','207413631')
i=s.index('    targets =')
s=s[:i]+'''    # Two recurrent repolarization episodes. The direction and sign are
    # stable within each run, independent of the conduction switches.
    axes = cal[0, 4, :12][:, [70, 144, 76]].copy()
    axes /= np.sqrt(np.mean(axes**2, axis=0))
    loads = np.zeros((N_BEATS, 2))
    length = int(rng.integers(6, 11))
    cuts = np.sort(rng.choice(np.arange(1, 16), size=2, replace=False))
    mode = int(rng.integers(2))
    for start, size in [(cuts[0], length), (cuts[1]+length, 16-length)]:
        peak = rng.choice([-1., 1.]) * rng.uniform(.095, .165)
        loads[start:start+size, mode] = peak * rng.uniform(.82, 1.18, size)
        mode = 1-mode
    background = _sample_ar1(.042, .014)
    reflection = _sample_ar1(.095, .038)
    response = rng.uniform(.70, 1.25, 3)
    transit = rng.uniform(-3., 3.)

'''+s[i:]
s=s.replace('        # Re-enforce', '''        plateau = .25 * (1 + np.tanh((v-91)/5)) * (1 - np.tanh((v-128)/8))
        late = np.exp(-.5*((v-146)/14)**2)
        first, second = loads[n]
        y_ecg += np.outer(axes[:, 0] * first, plateau - .75*late)
        y_ecg += np.outer(axes[:, 1] * second, plateau + .75*late)
        y_ecg += np.outer(axes[:, 2] * background[n], plateau + .4*late)
        # Re-enforce''')
s=s.replace('        seg = 0', '''        # Vascular covariation, with a separately drifting reflection.
        for offset, value, scale in zip((137., 155., 146.), (first, second, reflection[n]), response):
            y_ppg += scale * value * np.exp(-.5*((u-p_off_seq[n]-offset-transit)/10)**2)

        seg = 0''')
s=s.replace('        # Additive artifacts', '''        # A transient on a single contact can resemble ST displacement.
        if rng.random() < .32:
            onset = rng.uniform(83., 107.)
            release = onset + rng.uniform(24., 54.)
            w_beat[rng.integers(2)] += rng.uniform(-.26, .26) * .25 * (
                1 + np.tanh((_T-onset)/5)) * (1 - np.tanh((_T-release)/8))

        # Additive artifacts''')
s=s.replace('        "is_outage":', '        "active": np.any(loads != 0, axis=1),\n        "is_outage":')
p.write_text(s)
p=Path('tests/verify.py')
s=p.read_text().replace('["Wave", "Slope", "Excursion", "ST", "T", "Outage"]','["Wave", "Excursion", "ActiveST", "QuietST", "Late", "Outage"]')
s=s.replace('    slope = 1000.0 * float(np.mean(np.abs(diff[:, 41:106] - diff[:, 40:105])))','').replace('np.mean(np.abs(np.mean(diff[:, 116:188], axis=1) - base))','np.mean(np.abs(diff[:, 124:180] - base[:, None]))')
s=s.replace('[wave, slope, excursion, st_err, t_err]', '[wave, excursion, st_err, t_err]').replace('[Wave, Slope, Excursion, ST, T]', '[Wave, Excursion, ST, Late]').replace('(N_BEATS, 5)', '(N_BEATS, 4)')
s=s.replace('            subj_vec[:5] = np.mean(beat_scores, axis=0)', '''            active = rec["active"]
            assert int(active.sum()) == 16
            subj_vec[:2] = beat_scores[:, :2].mean(axis=0)
            subj_vec[2] = beat_scores[active, 2].mean()
            subj_vec[3] = beat_scores[~active, 2].mean()
            subj_vec[4] = beat_scores[:, 3].mean()''')
p.write_text(s)
