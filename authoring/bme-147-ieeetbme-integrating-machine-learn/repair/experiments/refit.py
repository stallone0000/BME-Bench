from pathlib import Path
s=Path('main.sh').read_text()
s=s.replace('        J = (\n            500.0', '''        # Track horizontal landmark paths in addition to orientations.
        # Remove the shared vertical offset when matching segment geometry.
        J_landmark = 0.
        if refined_kinematics is not None:
            error = model.f_markers.map(N + 1)(Qs) - observed
            dy = error[1::3, :]
            relative = dy - ca.repmat(ca.sum1(dy) / dy.size1(), dy.size1(), 1)
            J_landmark = ca.sumsqr(error[::3, :]) + ca.sumsqr(error[2::3, :]) + ca.sumsqr(relative)
        J = (
            750.0 * J_landmark
            + 380.0''').replace('1.8, 1.25, 2.1','1.95, 1.25, 1.95')
s=s.replace('        if defect2 < defect','        if defect2 < defect')
Path("v6.sh").write_text(s)
