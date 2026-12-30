from pathlib import Path
import sys
t=Path(sys.argv[1])/'tests'
p=t/'b_metrics.py'
s=p.read_text().replace('    rec_transport = float(np.mean(rel_l1s))','''    # Transport the committed targets into follow-up coordinates too.
    # Each of the two adjoint pairs must agree on the intersection mass.
    for row, plan in enumerate(plans_true):
        occupied = reference_occupancy(plan, g64, sp)
        volume = reference_deposit(plan, f64, sp)
        for sub, exact in ((occupied,reference_occupancy(plan,gt64,sp)),
                           (volume,reference_deposit(plan,ft64,sp))):
            rel_l1s.append(float(np.sum(np.abs(sub-exact))/np.sum(exact)))
        for col, mask in enumerate(masks):
            err = max(abs(np.sum(occupied[mask])-np.sum(M_sub[col][plan])),
                      abs(np.sum(volume[mask])-np.sum(R_sub[col][plan])))
            if err > TOL_MASS_CONSISTENCY:
                errors.append(f"adjoint intersection mismatch {row},{col}: {err}")
    rec_transport = float(np.mean(rel_l1s))''')
p.write_text(s)
p=t/'b_grader.py'
s=p.read_text().replace('PAIRS_PER_REGIME = 32','PAIRS_PER_REGIME = 40')
p.write_text(s)
