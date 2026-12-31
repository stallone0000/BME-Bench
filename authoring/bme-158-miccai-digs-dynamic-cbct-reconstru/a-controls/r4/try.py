from pathlib import Path
import os
s=Path('r3.sh').read_text()
s=s.replace('def reconstruct_scan(',Path('tracks.py').read_text()+'def reconstruct_scan(')
s=s.replace('n_vox=21','n_vox=25').replace('topk(3700)','topk(6200)').replace('sigma = 0.065','sigma = 0.053')
s=s.replace('nv / 6','nv / 8').replace('19.01','26.01')
s=s[:s.index('    # Both mode')] + '''    field, clock = fit_tracks(input_npz, scene, basis, ffd)
    v_grid = torch.nn.Parameter(field.clone())
    t_grid = torch.nn.Parameter(clock.clone())
''' + s[s.index('    rasts = _make'):]
s=s.replace('0.005, 0.017','0.00038, 0.003').replace('205, 32, 4','157, 0, 3').replace('factor *= 0.22','factor *= 1.0')
s=s[:s.index('        bend = sum(v_grid')] + '''        reg = (
            1.2 * (v_grid - field).square().mean()
            + 0.001 * (time - basis @ clock).square().mean()
''' + s[s.index('            + 0.00012'):]
Path(os.environ['t']+'/solution/solve.sh').write_text(s)
