from pathlib import Path
import os, subprocess, re
p=Path(os.environ["t"])/"solution/solve.sh"
s=Path('pilot-solve.sh').read_text()
s=s.replace('steps, warm, batch = 157, 0, 3','steps, batch = 190, 3')
s=s.replace('    eye = torch.eye(t_net.nc, device=dev)','    eye = torch.eye(t_net.nc, device=dev)')
s=s[:s.index('        frac = max')] + '''        factor = 0.05 + 0.95 * math.cos(it / steps * math.pi / 2) ** 2
        for group, lr in zip(opt.param_groups, rates):
            group["lr"] = lr * factor
        opt.zero_grad(set_to_none=True)
        moved, opacity, sc, rt, K, reg = move(*params, batches[it])
        outputs = []
        for j, i in enumerate(ids):
''' + s[s.index('            outputs.append('):]
s=re.sub(r' if dynamic else (xyz|dn|None)', '',s)
s=s.replace('    for i in range(240):','''    # Re-evaluate spline support as the canonical point estimates change.
    # Captured kernels reference the same design buffer at all three scales.
    for i in range(240):''')
s=s.replace('    field, clock = fit_tracks', '''    # Keep the feature-only solution as a noisy observation. Joint image fitting
    # can adjust either factor while penalizing departure from measured motion.
    field, clock = fit_tracks''')
s=s.replace('        if \'tag_uv\' not in data:',"        if 'tag_uv' not in data or (data['tag_valid'].sum(0) >= 6).sum() < 3:")
s=s.replace('Deformation-Informed 4D Gaussian Splatting Dynamic CBCT Reconstruction.', 'Dynamic CBCT with single-view feature tracking and joint material transport.')
s=s.replace('    from cbct4d.panel import calibrated_scene','    from cbct4d.panel import calibrated_scene')
def formatcode(m):
    return m[1]+subprocess.run(['uvx','--offline','ruff','format','--line-length=100','-'],input=m[2],text=True,check=True,capture_output=True).stdout+'EOF'
s=re.sub(r"(cat << 'EOF' > [^\n]+\n)(.*?)\nEOF", formatcode, s, flags=re.S)
p.write_text(s)
