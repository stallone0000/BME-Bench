from pathlib import Path
path=Path('tests/grader.py')
s=path.read_text().replace('Blind independent hidden verifier','Hidden verifier').replace('784319','3089393').replace('= 160, 6,','= 112, 6,')
s=s.replace('    "frame_err": {"pool": 0.210, "max_regime": 0.300},','    "link_err": {"pool": 0.20, "max_regime": 0.31},\n    "frame_err": {"pool": 0.37, "max_regime": 0.50},')
s=s.replace('    cap_a = _smooth','''    # Independent strip histories. Reagent delivery deteriorates abruptly
    # in one RNA cycle. RNA content has an additional shared residual.
    strip = np.arange(N) // 4
    nstrip = N // 4
    regime = int(cfg["id"][1:3])
    weak = rng.integers(3, size=nstrip)
    wash = rng.uniform(.86, 1.15, (nstrip,3))
    wash[np.arange(nstrip),weak] *= rng.uniform(.17, .48, nstrip)
    spread = rng.uniform(.32, .72, nstrip) if regime not in (2, 7, 11) else rng.uniform(.55, .85, nstrip)
    activity = np.exp(spread[strip,None,None] * rng.standard_normal((N,S,S)))
    cap_a = _smooth''')
s=s.replace('cfg["depth_r"][m] * cell_size * cap_r * eps_r','(1.48 * cfg["depth_r"][m] * wash[strip,m,None,None]\n                    * cell_size * activity * cap_r * eps_r)')
s=s.replace('    batch = {','''    # The three unindexed stacks were read out in independent orders.
    slot = rng.random((nstrip,4,3)).argsort(axis=1).reshape(N,3)
    source = 4*strip[:,None] + slot
    rna[source, np.arange(3)] = rna.copy()
    link = (source - np.arange(N)[:,None]) % 4
    batch = {''').replace('{"z": z_anchor, "pose": pose,','{"z": z_anchor, "pose": 72*link + pose,')
s=s.replace('    if pose.shape !=','    width = 1 if N == 1 else 4\n    if pose.shape !=').replace('np.any(pose > 71)','np.any(pose >= 72 * width)').replace('issues.append(f"pose out of 0..71: min={pose.min()}, max={pose.max()}")','''issues.append("acquisition code out of range")
    else:
        slots = (pose.astype(np.int64) // 72 + np.arange(N)[:, None]) % width
        if not np.all(np.sort(slots.reshape(-1,width,3), axis=1) == np.arange(width)[None,:,None]):
            issues.append("RNA acquisition reused within strip")''')
s=s.replace('    frame_err = float','    link_err = float(np.mean(pose64 // 72 != truth["pose"] // 72))\n    frame_err = float').replace('        "frame_err": frame_err,','        "link_err": link_err,\n        "frame_err": frame_err,').replace('            "frame_err": float','            "link_err": float(np.mean([x["link_err"] for x in batch_scores])),\n            "frame_err": float')
s=s.replace('check_input_immut=(b_idx == 0)','check_input_immut=True').replace('check_input_immut=False)','check_input_immut=True)')
path.write_text(s)
