from pathlib import Path
import subprocess
a=Path(__file__).resolve().parents[1]
root=a.parents[1]
t=root/'tasks'/a.name
ref=a/'r2/preliminary/tests'
p='b_phantom_gen.py'
s=(ref/p).read_text().replace('[3.0, 6.0]^3','[3.4, 5.4]^3').replace('0.045 mm safeguard','0.038 mm safeguard')
s=s.replace('    return y - x','''    # The finite difference Jacobian is inappropriate outside the box.
    # Refine the few remaining edge samples using the clamped map directly.
    active = np.flatnonzero(np.max(np.abs(res),axis=-1)>1.e-8)
    points = y.reshape(-1,3)
    for _ in range(100):
        if not active.size:
            return y - x
        pos = points[active]
        q = (pos / sp).T
        residual = pos + np.column_stack([
            map_coordinates(g_true[...,d],q,order=1,mode="nearest")
            for d in range(3)]) - x.reshape(-1,3)[active]
        points[active] -= .75*residual
        active = active[np.max(np.abs(residual),axis=1)>1.e-9]
    raise ArithmeticError("reference inverse did not converge")''')
s=s.replace('> 20.0:', '> 19.2:')
(t/'tests'/p).write_text(s)
p='b_metrics.py'
s=(ref/p).read_text().replace('SAFEGUARD_MAX_COV_ERR = 0.04','SAFEGUARD_MAX_COV_ERR = 0.045\nSAFEGUARD_TARGET_MM = 0.49').replace('SAFEGUARD_MAX_DISP_MM = 20.0','SAFEGUARD_MAX_DISP_MM = 19.2')
s=s[:s.index('    if max_cov_err >')] + s[s.index('    # 4 primary'):].replace('# 4 primary','# Five primary')
s=s.replace('    Jf_true = compute_jacobian_det','''    # Every patient must be inside the joint localization/coverage envelope.
    patient_risk = float(np.hypot(max_cov_err/SAFEGUARD_MAX_COV_ERR,
                                  target_disp_mm/SAFEGUARD_TARGET_MM))
    if patient_risk > 1:
        errors.append(f"patient risk {patient_risk:.6g} exceeds one")

    Jf_true = compute_jacobian_det''')
s=s.replace('            "max_cov_err": max_cov_err,','            "max_cov_err": max_cov_err,\n            "patient_risk": patient_risk,')
s=s.replace('"target_displacement_mm": 0.183,','"target_displacement_mm": 0.179,')
(t/'tests'/p).write_text(s)
subprocess.run(['python3',str(a/'r2/contract.py')],check=True)
p=t/'environment/CONTRACT.md'
s=p.read_text().replace('The largest absolute difference between recomputed C(P,W) and C(P,W*) is at most 0.045 across all eight entries.', 'Let E be the largest absolute difference between recomputed C(P,W) and C(P,W*) over all eight coverage entries, and T the target displacement RMS in mm for this pair. The joint patient error sqrt((E/0.045)² + (T/0.49)²) must be at most 1. This bounds both localization and coverage even for a single subject.').replace('over the **union** of the two plans','over the **union** of the two reference plans')
p.write_text(s)
(a/'r2/fresh.py').write_text((t/'tests/b_grader.py').read_text().replace('MASTER_SEED = 684127','MASTER_SEED = 197231767'))
