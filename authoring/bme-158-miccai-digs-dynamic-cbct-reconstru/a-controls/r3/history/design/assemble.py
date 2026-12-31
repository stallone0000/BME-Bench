from pathlib import Path
import sys
s=Path('../r2-oracle-archived.sh').read_text()
s=s[:s.index('    # 1. Outlier')] + Path('fit.py').read_text() + s[s.index('        np.savez('):]
for a,b in [('def _compute_ssim_2d','def _make_rasterizers'),('def _median_despike_2d','def _backproject_init'),('    GaussianVoxelizationSettings,',')\n\nfrom cbct4d.dataset'),('from cbct4d.dataset import Scene','from cbct4d.ffd')]:
    s=s[:s.index(a)]+s[s.index(b,s.index(a)):]
s=s.replace("grid_spacing, dtype=np.float32","grid_spacing, dtype=np.float64").replace("t_spacing=np.float32","t_spacing=np.float64")
Path(sys.argv[1]).write_text(s)
s=s.replace('        self.history = r*',Path("denoise.py").read_text()+'        self.history = r*')
s=s.replace('        return line.clip',Path("filter.py").read_text()+'        return line.clip')
s=s.replace('from scipy.ndimage import gaussian_filter, distance_transform_edt','from scipy.ndimage import gaussian_filter')
s=s[:s.index('        if invalid.any()')]+s[s.index('        if self.history is None:'):]
s=s.replace('        mixed = flux/np.median(monitor)','''        good = np.abs(monitor - np.median(monitor)) <= .012
        mixed = flux / np.mean(monitor[good])''')
s=s.replace('        read = np.exp', '''        if np.max(np.abs(axes @ shift - gauge)) < .85:
            shift = axes.T @ gauge / 4
        read = np.exp''')
Path(sys.argv[1]).write_text(s)
s=s.replace('self.design = axes[','self.axes = axes\n        self.design = axes[').replace('abs(axes @ shift','abs(self.axes @ shift').replace('shift = axes.T','shift = self.axes.T')
s=s[:s.index('    disps = []')]+'''    # The world derivative is linear in coefficients. Interpolate each
    # spatial factor once, then combine at arbitrary continuous times.
    eye = torch.eye(3, device=dev)
    fields = [ffd(pts, ctrl.contiguous()) for ctrl in v_grid.unbind(-1)]
    u, jac = (torch.stack(items) for items in zip(*fields))
    disp = torch.einsum("tr,rpi->tpi", w_q, u)
    K = eye + torch.einsum("tr,rpij->tpij", w_q, jac-eye)
    return disp.cpu().numpy(), K.cpu().numpy()


'''+s[s.index('def main()'):]
Path(sys.argv[1]).write_text(s)
s=s.replace('from scipy.ndimage import gaussian_filter','from scipy.ndimage import gaussian_filter, convolve').replace('            from scipy.ndimage import convolve\n','').replace('trans.clip(.004,1.)','trans.clip(.004,1.3)')
Path(sys.argv[1]).write_text(s)
s=s.replace('    d = np.load(os.path.join(model_dir, "deform.npz"), allow_pickle=False)','    with np.load(os.path.join(model_dir, "deform.npz"), allow_pickle=False) as state:\n        d = dict(state)')
Path(sys.argv[1]).write_text(s)
