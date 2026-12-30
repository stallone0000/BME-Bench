from pathlib import Path
root=Path(__file__).resolve().parents[1]
task=root.parents[1]/'tasks'/root.name
p=task/'tests/verify.py'
s=p.read_text()
s=s.replace('        if before != hash_input_dict(data):','''        if ok:
            reachable = data["initial"] > 0
            for r in range(6):
                if r:
                    transition = data["transition"][r-1]
                    reachable = (transition[reachable] > 0).any(axis=0)
                    if r >= data["seen"]:
                        if np.max(np.abs(prob[:,r]-prob[:,r-1]@transition)) > 1.e-6:
                            ok, msg = False, "inconsistent target forecast"
                if np.any(prob[:,r,~reachable] > 1.e-7):
                    ok, msg = False, "positive mass in unreachable slot"
        if before != hash_input_dict(data):''')
s=s.replace('            if first is not None and name in', '''            if first is not None and name == "edge_singleton_N1":
                # Change only the sign convention of the controller reference.
                sign = np.array([1.,-1.,-1.,1.,-1.,1.])
                alt = dict(data)
                for key in ("polarity","mixing","diode"):
                    alt[key] = data[key]*sign[:,None]
                alt["flip"] = np.where((sign[:-1]!=sign[1:])[:,None,None],
                                       1-data["flip"],data["flip"])
                other = release(rec, fam, f"relabel{deadline}", infer_fn, alt)
                if other is not None:
                    diff = max(np.abs(a-b).max() for a,b in zip(first,other))
                    rec.record(fam, f"phase_convention{deadline}", diff<=1.e-5,
                               f"maximum difference {diff:.3e}")
            if first is not None and name in''')
p.write_text(s)
p=task/'environment/CONTRACT.md'
s=p.read_text().replace('subject to the probability checks but excluded from the risks','excluded from the risks but subject to all probability checks')
s=s.replace('with each row sum within 1e−6 of one.', '''with each row sum within 1e−6 of one. A slot is reachable in run zero if its initial mass is positive and in each later run if some previously reachable slot has positive transition probability to it. Every unreachable slot must have mass at most 1e−7. For r=4,5 in the initial release, P[:,r] must match P[:,r−1] @ transition[r−1] entrywise within 1e−6.''')
s=s.replace('There are no risk thresholds on these separate probes.', '''There are no risk thresholds on these separate probes.

The singleton check includes two physically equivalent controller conventions at both deadlines. For l = (+1,−1,−1,+1,−1,+1), each row r of `polarity`, `mixing` and `diode` is multiplied by l[r]. Each flip[r] with l[r] ≠ l[r+1] becomes 1−flip[r]. All other fields stay fixed, including the electrical pickup waveforms. This relabels phase to l[r] g[r] without changing the displayed stimuli or the requested coordinates. The maximum absolute change in either P or M must be at most 0.00001 on this paired check.''')
p.write_text(s)
for p in [task/'solution/inverse.py',root/'a-controls/decoupled_or_static/inverse.py']:
    s=p.read_text().replace('    P = .96*P + .04/6','''    support = p['initial'] > 0
    for i in range(r):
        if i:
            support = (p['transition'][i-1,support] > 0).any(axis=0)
        P[:,i] = .96*P[:,i] + .04*support/support.sum()''')
    p.write_text(s)
