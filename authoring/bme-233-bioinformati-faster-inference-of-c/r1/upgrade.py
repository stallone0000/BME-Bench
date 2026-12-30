from pathlib import Path
orig=Path('../../easy-pool')/(Path.cwd().name+'__round-0')/'tests/grade.py'
out=Path('../../tasks')/Path.cwd().name/'tests/grade.py'
s=orig.read_text()
s=s.replace('LOCK_MAX = 0.720','LOCK_MAX = {"crash": .445, "reversal": .485, "founder": .780, "contact": .625}').replace('LOCK_MEAN = 0.560','LOCK_MEAN = .480')
s=s.replace('def snapshot_aux',Path('r1/chain.py').read_text()+'def snapshot_aux')
s=s.replace('h10_', 'h00_').replace('h11_', 'h01_')
s=s.replace('        # 4. Determinism','        # 4. Determinism')
s=s[:s.index('            ns_a =')]+'''            first = tuple(np.copy(arr) for arr in sfs_mod.evaluate(ns_im, ep_snap.copy(), rank_im, pr_snap.copy()))
'''+s[s.index('        except Exception as exc:',s.index('            ns_a =')):]
s=s.replace('Families 1-6: 12 Scored Histories across 6','Families 1-4: 12 scored histories across 4')
s=s.replace('        cache_ok = (','''        mass_error = float(np.max(np.abs(H.sum(axis=1) - T_ref.sum(axis=1))))
        cache_ok = (
            mass_error <= 2e-8 and''')
s=s.replace('            "orth_U": orth_U,','            "mass_error": mass_error,\n            "orth_U": orth_U,')
s=s.replace('        # Check 3: Per-history peak lock (all 5 channels <= 0.720)','        # Check 3: six-horizon replay, including cumulative mutation input')
s=s.replace('scores, score_meta = compute_scores(T_ref, F_ref, H, D, E)','scores, trajectory = rollout(ns, T_ref, F_ref, H, D, E)')
s=s.replace('scores <= LOCK_MAX)', 'scores <= LOCK_MAX[regime])')
s=s.replace('''            "limit": LOCK_MAX,
            "raw_peaks": score_meta["raw_peaks"],
            "bg_peaks": score_meta["bg_peaks"],''','''            "limit": LOCK_MAX[regime],
            "trajectory": trajectory,''')
s=s.replace('    fam_pool =', '''    if import_ok and sfs_mod is not None and 'first' in locals():
        try:
            last = sfs_mod.evaluate(ns_im, ep_snap.copy(), rank_im, pr_snap.copy())
            diffs = [float(np.max(np.abs(x-y))) for x,y in zip(first,last,strict=True)]
            record(fam_ab, "determinism_and_order_independence",
                   len(diffs) == 8 and all(v <= 1e-12 for v in diffs), {"max_diffs":diffs})
        except Exception as exc:
            record(fam_ab, "determinism_and_order_independence", False, {"error":str(exc)})
    fam_pool =''')
out.write_text(s)
