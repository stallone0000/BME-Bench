from pathlib import Path
p=Path("solution/solve.sh")
s=p.read_text().replace('float(nt - 1) / max(float(target_nc - 4), 1.0)','float(nt - 1) / (float(target_nc - 4) + 1e-4)')
s=s.replace('    # Precompute static interior', '''    # With conserved mass the axial projection centroid tracks mean SI motion.
    # Correct detector offsets first, then seed a smooth breathing component.
    if nt >= 32:
        with torch.no_grad():
            height = projs_clean.shape[1]
            rows = torch.arange(height, device=dev) + 0.5 - height/2
            v_mm = rows * scanner_cfg["dDetector"][1]
            flex = torch.as_tensor(scanner_cfg["offDetector"][1], device=dev)
            profile = projs_clean.sum(-1)
            center = (profile @ v_mm) / profile.sum(-1).clamp_min(1e-5) - flex
            trace = (center - center.mean()) * scanner_cfg["DSO"] / scanner_cfg["DSD"]
            # Regularized projection onto the continuous time basis.
            D2 = torch.diff(eye_nc, n=2, dim=0)
            lhs = B_train.T @ B_train + 0.04 * D2.T @ D2 + 1e-4 * eye_nc
            signal = torch.linalg.solve(lhs.cpu(), (B_train.T @ trace).cpu()).to(dev)
            t_grid[:, 0] = (signal * 10).clamp(-0.75, 0.75)
            axes = [(torch.arange(n, device=dev)-1)*2/(n-3)-1 for n in (gx,gy,gz)]
            x,y,z = torch.meshgrid(*axes, indexing="ij")
            weight = torch.exp(-1.4*(x*x+y*y+z*z))
            # Greater longitudinal excursion at the base and anterior expansion.
            v_grid[...,0] = .19 * weight[...,None] * torch.stack(
                [x*.6, .45+y*.7, z-1], dim=-1)

    # Precompute static interior''')
s=s.replace('torch.linalg.det(K)[:, None].clamp_min(0.15)','torch.sum(K[:,0]*torch.linalg.cross(K[:,1], K[:,2]), dim=-1, keepdim=True)')
s=s[:s.index('sed -i \'/, jacobians')] + '''python3 - <<'PYTHON'
from pathlib import Path
p = Path('/workspace/cbct4d/gaussian/render_query.py')
s = p.read_text()
if 'density / torch.linalg.det' not in s:
    lines = []
    for line in s.splitlines():
        lines.append(line)
        if ', jacobians = pc.deformation(' in line:
            lines.append('            density = density / torch.linalg.det(jacobians)[:, None]')
    p.write_text(chr(10).join(lines) + chr(10))
PYTHON
'''
p.write_text(s)
