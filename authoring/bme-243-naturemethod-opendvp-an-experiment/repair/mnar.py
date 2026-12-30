from pathlib import Path
p=Path('repair/v13/solve.sh')
s=Path("repair/candidate/solve.sh").read_text()
s=s.replace('    beta = np.zeros((p, Z.shape[1] + 3))','''    from scipy.special import expit
    # Infer the background loss rate from bright proteins, then locate
    # the detection transition on the measured (pre-calibration) scale.
    detected = np.isfinite(x)
    response = adata.layers["response"]
    signal = pred + response
    keep = np.clip(detected[signal >= np.median(signal)].mean(), .75, .999)
    lo, hi = np.percentile(signal, [0,80])
    for _ in range(14):
        mid = (lo + hi) / 2
        if keep * expit(2*(signal-mid)).mean() > detected.mean():
            lo = mid
        else:
            hi = mid
    counts = detected.T @ g
    weak = np.minimum(counts[:, :3], counts[:, 3:])
    sparse = (np.clip((12 - counts) / 10, 0, 1) @ g.T).T
    beta = np.zeros((p, Z.shape[1] + 3))''')
s=s.replace('        w = weight.T[:, :, None] * design','''        signal = fit + mu + response
        prob = expit(2*(signal-mid))
        # Censored observations also supply evidence about abundance.
        # Use the Bernoulli score and Fisher information, downweighting
        # missing high-signal values likely lost to unrelated causes.
        q = 2*(1-prob)/(1-keep*prob)
        info = q**2 * keep*prob * (1-keep*prob)
        score = q * (detected - keep*prob)
        weight *= 1 - sparse * (0.8 if j < 3 else np.clip((np.nan_to_num(x-fit)-0.25)*3, 0, 1))
        likelihood = .04 + .1 * sparse
        w = (weight+likelihood*info).T[:, :, None] * design''')
s=s.replace('        target = np.nan_to_num(x - fit).T','        target = (weight * np.nan_to_num(x-fit) + likelihood*score).T').replace('rhs = (w.transpose','rhs = (design.transpose')
s=s.replace('        rhs -= (prior @ beta[:, :, None])[:, :, 0]','''        # Avoid extrapolating a shift from a handful of detections.
        low = np.clip((mid + 1.4 - mu)/.7, 0, 1)
        prior[:,7:10,7:10] += np.eye(3) * (30 * low[:,None,None] * np.clip((14-weak[:,None,:])/10,0,1))
        rhs -= (prior @ beta[:, :, None])[:, :, 0]''')
p.write_text(s)
