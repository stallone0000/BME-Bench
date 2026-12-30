from pathlib import Path
a=Path(__file__).resolve().parents[1]
root=a.parents[1]
src=root/'easy-pool'/(a.name+'__round-1')/'tests'
dest=root/'tasks'/a.name/'tests'
p='b_phantom_gen.py'
s=(src/p).read_text().replace('Independent blind synthetic phantom & acquisition generator strictly from CONTRACT.md.', 'Longitudinal phantom with two oblique, sequentially filtered acquisitions.')
s=s.replace('import numpy as np','import numpy as np\nfrom scipy.spatial.transform import Rotation')
s=s.replace('28, 35','28, 33').replace('[28, 34]','[28, 32]').replace('spacing = rng.uniform(3.0, 6.0, size=3).astype(np.float64)','''# Balance resolution and thick-slice direction across protocol strata.
        sp0 = 3.4 + 0.25 * (case_index % 4)
        spacing = rng.permutation(sp0 + np.array([0., .55, 1.1])) + rng.uniform(0., .15, 3)''')
s=s.replace('B = np.clip(B_raw * (b_target_rms / max(b_in_rms, 0.2)), -cfg["b_clip"], cfg["b_clip"])','''B = 4*np.tanh(B_raw * (b_target_rms / max(b_in_rms, 0.2)) / 4)
        dB = np.gradient(B, spacing[0], axis=0)
        if np.max(np.abs(dB[follow_skull])) > .56:
            continue

        # Packet poses are centred in the Lie algebra of rotations.
        omega = rng.normal(size=(2,4,3))
        omega -= omega.mean(axis=1, keepdims=True)
        rms = np.sqrt(np.sum(omega**2, axis=2).mean(axis=1))
        bounds = (3.4, 4.5) if regime in ('Motion','Compound') else (2.6, 3.6)
        omega *= (np.deg2rad(rng.uniform(*bounds, size=2))/rms)[:,None,None]
        poses = Rotation.from_rotvec(omega.reshape(-1,3)).as_matrix().reshape(2,4,3,3)''')
s=s.replace('''            p_phys = phys + g_true + t_map
            p_phys[..., 0] += pol * B''','''            # Warps do not commute. The scanner first moves the sampling
            # location, then nominal anatomy is evaluated at that position.
            offset = phys - centre
            offset[...,0] += pol * B
            q = centre + t_map + np.einsum('...ij,...j->...i', poses[m][km], offset)
            p_phys = q + sample_vector_field_trilinear(g_true, np.moveaxis(q / spacing, -1, 0))''')
s=s.replace('sig = clean * (1.0 + a_map)','sig = clean * (1.0 + a_map) * (1.0 + pol * dB)')
s=s.replace('            # Additive Gaussian noise','''            # Causal through-plane response in acquisition order.
            axis = 2-m
            rho = (.28,.34)[m]
            views = np.moveaxis(sig,axis,0)[::int(pol)]
            inside = np.moveaxis(follow_skull,axis,0)[::int(pol)]
            carry = np.zeros(views.shape[1:])
            for plane, support in zip(views,inside):
                carry = np.where(support, (1-rho)*plane + rho*carry, 0.)
                plane[:] = carry

            # Additive Gaussian noise''')
s=s.replace('"B": B,','"B": B,\n                "omega": omega,')
s='\n'.join(l for l in s.split('\n') if '"b_clip"' not in l)
(dest/p).write_text(s)
p='b_grader.py'
s=(src/p).read_text().replace('Independent blind Role B grader for longitudinal target audit under interleaved motion.', 'Longitudinal target audit under coupled acquisition distortion.').replace('PAIRS_PER_REGIME = 40','MASTER_SEED = 684127\nPAIRS_PER_REGIME = 32').replace('generate_case(regime, idx)','generate_case(regime, idx, MASTER_SEED)').replace('4 Regimes x 40 independent pairs = 160 graded pairs','four cohorts of independent exams')
s=s.replace('            cid = case["case_id"]','            cid = case["case_id"]\n            if idx % 8 == 0: print(cid, round(time.monotonic()-t_start,2), flush=True)')
s=s.replace('if not isinstance(cov_sub, np.ndarray) or cov_sub.shape != (2, 2):','if not isinstance(cov_sub, np.ndarray) or cov_sub.shape != (2, 2) or cov_sub.dtype.kind not in "fiu":').replace('plans_sub.shape != (2,) + brain.shape:', 'plans_sub.shape != (2,) + brain.shape or plans_sub.dtype.kind not in "fiub":')
s=s.replace('val = float("inf")','val = None').replace('val if np.isfinite(val) else None','val').replace('round(headroom_pct, 2) if np.isfinite(val) else None','round(headroom_pct, 2) if val is not None else None')
(dest/p).write_text(s)
p='b_metrics.py'
s=(src/p).read_text().replace('    "Pooled": {','    "Pooled": {').replace('        "recurrence_transport": 0.', '        "shear": 0.02,\n        "recurrence_transport": 0.')
s=s.replace('def evaluate_pair(','''def shape_strain(u, sp, mask):
    # Trace-free Green-Lagrange strain, insensitive to rigid rotations.
    F = np.stack(np.gradient(u, *sp, axis=(0,1,2)), -1)[mask] + np.eye(3)
    C = np.swapaxes(F, 1, 2) @ F
    return .5 * (C - np.trace(C, axis1=1, axis2=2)[:,None,None]*np.eye(3)/3)


def evaluate_pair(''')
s=s.replace('    rel_l1s = []','''    shear = np.sqrt(.5 * sum(np.mean(np.sum(
        (shape_strain(u, sp, m)-shape_strain(v, sp, m))**2, axis=(1,2)))
        for u,v,m in ((f64,ft64,brain), (g64,gt64,post0_pos))))

    rel_l1s = []''').replace('            "recurrence_transport": rec_transport,','            "shear": float(shear),\n            "recurrence_transport": rec_transport,')
(dest/p).write_text(s)
