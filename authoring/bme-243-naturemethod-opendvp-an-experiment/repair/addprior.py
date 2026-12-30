from pathlib import Path
p=Path('repair/v13/solve.sh')
s=p.read_text().replace('    beta = np.zeros((p, Z.shape[1] + 3))','''    # With only a few detections, high observed values may reflect both
    # censoring and ion interference. Borrow a common baseline across slides.
    counts = np.isfinite(x).T @ g
    combined = counts[:, :3] + counts[:, 3:]
    weak = np.minimum(counts[:, :3], counts[:, 3:])
    scarce = np.clip((14 - weak) / 10, 0, 1)
    sparse = (np.clip((14 - counts) / 10, 0, 1) @ g.T).T
    beta = np.zeros((p, Z.shape[1] + 3))''')
s=s.replace('        w = weight.T[:, :, None] * design','''        # Downweight isolated high observations until there is independent
        # evidence from other cell mixtures and correlated expression fields.
        weight *= 1 - sparse * (0.8 if j < 3 else np.clip((x-fit-0.25)*3, 0, 1))
        weight = np.nan_to_num(weight)
        w = weight.T[:, :, None] * design''')
s=s.replace('        rhs -= (prior @ beta[:, :, None])[:, :, 0]','''        prior[:, 3:6, 3:6] += (np.eye(3) * (55 * np.clip((40-combined)/22,0,1))[:,None,:])
        prior[:, 6, 6] += 40 * scarce.max(1)
        prior[:, 7:10, 7:10] += np.eye(3) * (80 * scarce[:,None,:])
        rhs -= (prior @ beta[:, :, None])[:, :, 0]''')
p.write_text(s)
