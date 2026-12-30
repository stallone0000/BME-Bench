from pathlib import Path
p=Path("tests/ref_engine.py")
s=p.read_text()
s=s[:s.index("def compute_case_metrics")]+'''def compute_case_metrics(case, ref_beams_arr, ids, w):
    """Replay physical paths independently, carrying state across observations."""
    s_count, _, v = ref_beams_arr.shape
    cumulative = np.zeros((s_count, 3, v))
    peak = 0.
    nr = case['ranges'].shape[1]
    ng = case['gates'].shape[1]
    for s, live in enumerate(case["live"]):
        previous = heat = 0.
        for i in np.flatnonzero(live):
            g, r = (ids[i] // nr) % ng, ids[i] % nr
            end = (case['origin'][i] + case['gates'][i,g] +
                   case['delay'][i,r] + case['dwell'][i])
            heat *= np.exp(-(end - previous) / 28000.)
            heat += w[i]*case['loss'][i,r]
            peak = max(peak, heat)
            previous = end
            cumulative[s,case['stage'][i]:] += w[i]*ref_beams_arr[s,ids[i]]
    doses = cumulative[:,-1]
    T, B, E = [doses[:,case['lab']==label] for label in range(3)]
    interim = cumulative[:,:2,case['lab']==0]
    def rms(arr):
        return float(np.sqrt(np.mean(arr**2)))
    reports = np.array([ref_hard_criterion(d,case['lab']==0) for d in doses])
    return dict(ref_doses=doses,
                target=rms(T-10.),
                motion=rms(T-T.mean(axis=0)),
                distal=rms(B),
                interim=rms(interim - np.array([10./3,20./3])[None,:,None]),
                heat=float(peak),
                max_target=float(T.max()), max_distal=float(B.max()),
                max_entrance=float(E.max()), min_d95=float(reports[:,1].min()),
                min_v95=float(reports[:,0].min()))
'''
s=s.replace('    # Check CT grid','''    if "live" in case:
        live, stage, origin, loss = (case[key] for key in ("live","stage","origin","loss"))
        assert live.shape == (S,N) and np.isin(live,[0,1]).all() and live.any(0).all()
        assert stage.shape == origin.shape == (N,) and loss.shape == (N,R)
        assert (loss>0).all() and (origin>=0).all()
        masks = []
        for epoch in np.unique(stage):
            nodes = {frozenset(np.flatnonzero(live[:,i])) for i in np.flatnonzero(stage==epoch)}
            assert set.union(set(),*nodes)==set(range(S)) and sum(map(len,nodes))==S
            if epoch==0:
                assert len(nodes)==1
            else:
                assert all(any(node<=parent for parent in masks) for node in nodes)
            masks = nodes
        for row in live.astype(bool):
            assert np.all(np.diff(origin[row])>=clock[-1])
            assert np.all(np.diff(stage[row])>=0)
            if N>3:
                assert set(stage[row])=={0,1,2}

    # Check CT grid''')
p.write_text(s)
