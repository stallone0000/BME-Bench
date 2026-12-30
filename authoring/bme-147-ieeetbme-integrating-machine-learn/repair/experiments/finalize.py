from pathlib import Path
import re
s=Path("v3.sh").read_text()
v4=Path('v4.sh').read_text()
s=s[:s.index('    # Self-consistency check')]+v4[v4.index('    # Check the actual nonlinear dynamics'):]
s=s.replace('    markers = marker_dict["markers"]\n    markers = canonical_markers(markers)','    markers = canonical_markers(marker_dict["markers"])')
s=s.replace('            if name.endswith(suffix):\n                base = name.removesuffix(suffix)\n                if not base.endswith(("_study", "_study_offsetRemoved")):\n                    result.setdefault(base, xyz)','            if name.endswith(suffix) and (suffix or not name.endswith(("_study", "_study_offsetRemoved"))):\n                result.setdefault(name.removesuffix(suffix), xyz)')
s=s.replace('    pel_keys = [k for k in ("r.ASIS", "L.ASIS", "r.PSIS", "L.PSIS") if k in mks]\n    pelvis_y = np.mean([mks[k][:, 1] for k in pel_keys], axis=0) if pel_keys else None','    pel_keys = ("r.ASIS", "L.ASIS", "r.PSIS", "L.PSIS")\n    pelvis_y = np.mean([mks[k][:, 1] for k in pel_keys], axis=0)')
s=s.replace('    # Load refined markers in meters (fixing upstream mm/m unit bug!)','    # Marker coordinates are in meters after TRC import.')
s=s.replace('        # Kinematics can lag impact. Only suppress low airborne forces.','        # Clearance can lag impact. Keep loaded transitions intact.')
s=s.replace('        no_support = np.convolve(absent.astype(float), np.ones(7), mode="same") >= 6','        no_support = np.convolve(np.pad(absent.astype(float), 3), np.ones(7), mode="valid") >= 6')
s=s.replace('        trc = refined_kinematics\n','        trc = refined_kinematics\n        landmarks = canonical_markers(trc["markers"])\n').replace('for v in trc["markers"][name].T','for v in landmarks[name].T')
s=s.replace('    # 4. Variable scaling & initial guess via upstream bounds_tracking & dataDrivenGuess_tracking','    # Derivative scales from the kinematic range of each coordinate.')
s=s.replace('    guess_gen = dataDrivenGuess_tracking(ik_interp, N, 1, JOINTS_23)\n    _ = guess_gen.getGuessPosition(sc_q_df)\n','').replace('from gait_dynamics.direct_collocation.initial_guess import dataDrivenGuess_tracking\n','')
s=s.replace('            tolerance=3,','            tolerance=setup["ipopt_tolerance"],').replace('    n_act = len(ACTUATED_JOINTS_15)\n','').replace('    filterNumpyArray,\n','').replace('from scipy.spatial.transform import Rotation\n\nfrom gait_dynamics.direct_collocation.bounds','\nfrom gait_dynamics.direct_collocation.bounds')
s=s.replace('    _, v_com, a_com =','    _, v_com, _ =').replace('filtfilt, find_peaks','filtfilt')
s=s.replace('        print(stats["return_status"], stats["iter_count"])','''        # This is a bounded-iteration estimator. Judge truncated iterates
        # by the unscaled physical model below, never by objective alone.
        if not np.isfinite(w_opt).all():
            raise RuntimeError(f"Nonfinite trajectory: {stats['return_status']}")''')
s=s.replace('            acts[:, k] = 0.01','            raise RuntimeError(f"Muscle fit failed at frame {k}: {res.info.status}")')
s=s.replace('    # Stage 1: Repaired foot-floor vertical kinematic refinement','''    if trial_meta.get("gait_style") == "treadmill" and "treadmill_belt_velocity_xz" not in trial_meta:
        raise ValueError("Treadmill data require treadmill_belt_velocity_xz")

    # Stage 1: Foot-floor vertical kinematic refinement''')
s=s.replace('            cop_target[side] = np.vstack([np.interp(t_grid, t_cop[loaded], row[loaded]) for row in cw])','''            if not np.any(loaded):
                cop_target[side] = np.zeros((3, N + 1))
                stance_w[side] = np.zeros(N + 1)
                continue
            cop_target[side] = np.vstack([np.interp(t_grid, t_cop[loaded], row[loaded]) for row in cw])''')
s=s.replace('    # 3. Whole-body Newtonian vertical impulse consistency check:\n    #    mean(Fy_r + Fy_l) must match mean(M * (a_com_y + g))!', '    # Estimate the vertical force scale from whole-body impulse.')
s=re.sub(r'(?m)^ +# Fixed bug:.*\n','',s)
s=re.sub(r'(?m)^( +# .*)!$',r'\1.',s)
s=s.replace('        # Anchor each contacting marker to its exact anatomical floor-plane height (removes both constant bias and wave drift!)','        # Use anatomical heights to anchor the common vertical offset.')
s=s.replace('    # Exact standing floor heights','    # Nominal standing floor heights')
s=s.replace('    # Use physical scales independent of lab offsets or noisy IK derivatives.','    # Limit the influence of lab offsets and noisy IK derivatives on scaling.')
p=next(Path('../../../tasks').glob('bme-147-*/solution/solve.sh'))
p.write_text(s)
