from pathlib import Path
import sys
t=Path(sys.argv[1])
v=t/'tests/run_verifier.py'
s=v.read_text().replace("Blind independent verifier","Packet verifier").replace('2026072100','33481701').replace('96-Recording Scored Suite (4 Regimes x 24 Recordings)','Scored suite')
s=s[:s.index('    O_sum =')] + '''
    for t in range(T):
''' + s[s.index('        fr = frames[t]'):]
s=s[:s.index('        for k in range(3):\n            if z_miss[k]')] + s[s.index('    return {\n        "W":'):]
s=s.replace('for c in tr["pres_idx"]:\n            L_sum','for c in tr["pres_idx"]:\n            if not tr["changed"][c]:\n                continue\n            L_sum')
s=s.replace('        for v in range(4, 142):','        for v in np.unique(ELEC_ANC[tr["pres_idx"], 2:]):')
s=s.replace('    return {\n        "W": W_sum / (T * 90),\n        "L": L_sum / max(L_cnt, 1),\n        "A": A_sum / (T * 90),','    assert L_cnt and I_cnt and F_cnt\n    return {\n        "W": np.sqrt(W_sum / (T * 90)),\n        "L": np.sqrt(L_sum / L_cnt),\n        "A": np.sqrt(A_sum / (T * 90)),').replace('        "O": O_sum / max(O_cnt, 1),\n','').replace('"F", "O"','"F"')
s=s.replace('        B = np.sqrt', '        B = np.sqrt')
# Integrate all unobserved draws on complete loss.
i=s.index('                z_prev =')
j=s.index('        for v in np.unique',i)
s=s[:i]+'''                roots = [(root_t, 1.)] if M else enumerate(fr["global_p"][tr["prev_root"]])
                channels = ZONE_CHANS[k]
                _, _, a, b, c = ELEC_ANC[channels].T
                cond = (lp[a-4,:,:,None,None] * lp[b-4,None,:,:,None]
                        * lp[c-4,None,None,:,:])
                for root, wr in roots:
                    Q = zp[k, root, tr["prev_zones"][k]]
                    w = (Q[None,:,None,None,None]*cond).reshape(len(c),625)
                    paths = C_sub + contribs[0,root]
                    bands = np.linalg.norm(paths.reshape(625,3,2),axis=2)
                    def risk(y, x):
                        return (np.sum(y*y) + np.sum(w @ np.sum(x*x,axis=1))
                                - 2*np.sum(y*(w @ x))) * .5
                    W_sum += wr*risk(D[channels],paths)
                    A_sum += wr*risk(A[channels],bands)

'''+s[j:]
s=s.replace('        C_paths = C_sub + contribs[0, root_t][None, :]\n        B_paths = np.sqrt(C_paths[:, 0::2] ** 2 + C_paths[:, 1::2] ** 2)\n','')
s=s.replace('                    scored_ok = False\n        except Exception as exc:', '                    raise RuntimeError(f"receiver exited {rc}")\n        except Exception as exc:')
v.write_text(s)
v=t/'tests/workloads.py'
s=v.read_text().replace('RECORDINGS_PER_REGIME = 24','RECORDINGS_PER_REGIME = 16')
s=s.replace('    frames = []','''    # Interleaved ADCs losing range and circular-buffer header sync.
    idx = np.arange(90)
    lane = np.where(idx % 5 == 0, 9, (idx // 5 + 2*(idx % 5)) % 9)
    slip = np.zeros(10, dtype=int)
    scale = np.ones(10)
    # A stressed interval changes both header and electrode hazards.
    start = int(rng.integers(3, 9))
    stop = int(rng.integers(15, 22))
    hazard = rng.uniform(.12, .27) if regime in ("Drift","Impulses") else rng.uniform(.25,.38)
    frames = []''',1).replace('        if t > 0:\n            resets = rng.random(90) < h','''        stress = start <= t < stop
        renew = rng.random(9) < (1 if not t else hazard + .29*stress)
        old_s, old_a = slip.copy(), scale.copy()
        targets = np.flatnonzero(renew)
        slip[targets] = rng.integers(-3,4,len(targets))
        scale[targets] = rng.choice([.72,1.,1.39],len(targets))
        changed = ((slip != old_s) | (scale != old_a))[lane]
        if t > 0:
            resets = rng.random(90) < h*(1 + .6*stress)''')
s=s.replace('rng.uniform(0.01, 0.08','rng.uniform(0.002, 0.035')
s=s.replace('            eeg = coeff_obs @ bank + g[pres_idx] @ aux + w + d','''            signal = coeff_obs @ bank + g[pres_idx] @ aux
            bus = lane[pres_idx]
            read_at = (np.arange(200) - slip[bus,None]) % 200
            eeg = scale[bus,None]*np.take_along_axis(signal,read_at,axis=1) + w + d''')
s=s.replace('            "nodes": nodes,','            "changed": changed,\n            "nodes": nodes,')
# Increase across-recording stability by using near-regular codewords
s=s.replace('    contribs = compute_contribs(book, kernels)\n\n    h =','''    Q = np.linalg.qr(rng.normal(size=(6,6)))[0]
    book = 13.2*(Q[:5] - Q[:5].mean(0)) + 7.2*Q[5]
    contribs = compute_contribs(book, kernels)

    h =''')
v.write_text(s)
