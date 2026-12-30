from pathlib import Path
p=Path("tests/hidden_regimes.py")
s=p.read_text().replace('rng: np.random.Generator) -> dict:', 'rng: np.random.Generator, previous=None):')
s=s.replace('    lam = meta["ambient"] + T @ S @ T.T','''    memory = S if previous is None else S + meta["carry"] * previous
    lam = meta["ambient"] + T @ memory @ T.T
    phase = 2 * np.pi / meta["period"] * (Y * meta["axis"]).sum(1)
    fringe = T @ np.column_stack([np.cos(phase), np.sin(phase)])
    fringe += rng.normal(0, meta["scatter"], size=(q, 2))''').replace('        "count": count,','''        "count": count,
        "fringe": fringe,
        "axis": meta["axis"].copy(),
        **{k: np.array(meta[k]) for k in ("carry", "scatter", "period")},''').replace('    }\n\n\ndef evaluate_section','    }, memory\n\n\ndef evaluate_section')
s=s.replace('K + 1e-12 * np.eye(N)','K')
s=s.replace('        B = apply_shear','''        theta3 = rng.uniform(-drive, drive, size=(2, 4))
        W = rng.normal(0.0, 0.032, size=(Q, 2))
        B = apply_shear''').replace('R - recoil * U, theta2)','''R - recoil * U + W, theta2)
        D = apply_shear(R + 0.4 * U - 1.25 * W, theta3)''').replace('np.abs(C).max() <= 0.94:', 'max(np.abs(C).max(), np.abs(D).max()) <= 0.94:')
s=s.replace('0.016, size=', '0.004, size=').replace('        "C": C,','''        "C": C,
        "D": D,''')
s=s.replace('    return section, latent','''    latent["recovery_meta"] = dict(
        bins=bins2, efficiency=rng.uniform(*cfg["eff2"],size=Q),
        rate=rate2*1.8, radius=rad2, ambient=amb2,
        mix=make_mix(Q, cfg["cap2_pair_frac"], *cfg["cap2_mix_p"], rng),
        scan=Phi_grid @ theta3.T + rng.normal(0., .004, size=(24,2)),
        slip=sigma, recoil=recoil)
    for name, carry in zip(("broad", "narrow", "recovery"), (0., .24, .34)):
        cap = latent[name + "_meta"]
        angle = rng.uniform(-np.pi, np.pi, size=Q)
        cap.update(carry=carry, axis=np.column_stack((np.cos(angle),np.sin(angle))),
                   period=rng.uniform(.14, .18), scatter=rng.uniform(.12, .16))
    return section, latent''')
s=s.replace('narrow: dict) -> tuple[dict, dict, dict]', 'narrow: dict, recovery: dict)').replace('            "count": cap','''            "axis": cap["axis"][q_perm].copy(),
            "fringe": cap["fringe"][q_perm].copy(),
            **{k: cap[k].copy() for k in ("period", "scatter", "carry")},
            "count": cap''').replace('perm_cap(narrow)\n','perm_cap(narrow), perm_cap(recovery)\n')
p.write_text(s)
p=Path("tests/worker.py")
s=p.read_text().replace('                return out\n','''                elif t == 2:
                    _send_msg(args.out_fd, {"cmd": "commit_p2", "P2": out})
                    reply = _recv_msg(args.in_fd)
                    if reply is None or reply.get("cmd") != "recovery_capture":
                        raise RuntimeError("Expected recovery_capture from grader")
                    recovery = _lock_dict(reply["capture"])
                    captures_locked.append(recovery)
                    capture_digests.append(_digest_dict(recovery))
                return out
''')
p.write_text(s)
