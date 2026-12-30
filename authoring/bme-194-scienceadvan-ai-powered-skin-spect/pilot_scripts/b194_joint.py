from pathlib import Path
p=Path('tests/phantoms.py')
s=p.read_text().replace('    out_mask = rng.random', '''    # A common spectral bias in the monitor pickoff, absent in the specimen arm.
    bias = rng.uniform(.018,.036)*np.sin(2*np.pi*rng.uniform(.8,2.)*t+rng.uniform(0,6))
    bias[W//2:] += rng.uniform(-.023,.023)
    bias += rng.normal(0.,.004,W)
    log_w += bias[:,None]*modes[:,4]
    out_mask = rng.random''')
p.write_text(s)
p=Path('solution/scan.c')
s=p.read_text().replace('double *restrict motion)', 'double *restrict motion, double *restrict lamp)').replace('double line[2*w][K], derivative','double line[2*w][K], returned[2*w][K], derivative').replace('state[k]=state[k]*persistence[k]+gain[offset+k]*r;', '''returned[row][k]=gain[offset+k]*r;
                state[k]=state[k]*persistence[k]+returned[row][k];''').replace('state[k]=g*persistence[k];','state[k]=g*persistence[k];\n                lamp[x*K+k]+=g*returned[row][k];')
p.write_text(s)
p=Path('solution/inverse.py')
s=p.read_text().replace('import ctypes as ct\nfrom pathlib import Path\nfrom scipy.ndimage import gaussian_filter1d, median_filter\n','')
s='''import ctypes as ct
from pathlib import Path
from scipy.ndimage import gaussian_filter1d, median_filter
'''+s
s=s.replace(']*9',']*10').replace('def restore(path, mixed, gain, refine=True):','''def reconstruct(path, refine=True):
    gain = fit_lamp(path.optics)
    mixed = (path.raw-path.calibration.dark_image)/(path.calibration.white_image*gain)''')
s=s.replace('    x0 = np.r_[((base-center)@np.linalg.inv(transform)).ravel(), np.zeros(w)]','''    # Fit specimen-arm corrections in orthonormal spectral coordinates.
    # The pickoff has one poorly constrained colour direction.
    modes = np.linalg.qr(opt['modes'][:,::-1])[0]
    lamp_sd = np.full(5, float(opt['ref'])/np.sqrt(2.7))
    lamp_sd[0] = .35
    lamp_scale = .00085
    x0 = np.r_[((base-center)@np.linalg.inv(transform)).ravel(), np.zeros(6*w)]''')
s=s.replace('vector[:-w]', 'vector[:-6*w]').replace('        d = d0+','''        beta = vector[-6*w:-w].reshape(w,5)*lamp_scale
        flux = drive*np.exp(beta@modes.T)
        d = d0+''')
s=s.replace('        loss = evaluate','        lamp = np.zeros((w,100))\n        loss = evaluate').replace('image,d,drive,data','image,d,flux,data').replace('decay,adj,motion)','decay,adj,motion,lamp)')
s=s.replace('        return loss, np.r_[(g@transform.T).ravel(), motion*shift_scale]','''        loss += .5*np.sum((beta/lamp_sd)**2)
        glamp = (lamp@modes + beta/lamp_sd**2)*lamp_scale
        return loss, np.r_[(g@transform.T).ravel(), glamp.ravel(), motion*shift_scale]''')
s=s.replace('[(24.,18),(7.,24),(4.7,32)]','[(28.,27),(8.,34),(4.7,49)]')
s=s.replace('    p = x0[:-w]', '''    beta = x0[-6*w:-w].reshape(w,5)*lamp_scale
    corrected = np.clip(gain*np.exp(beta@modes.T),.4,2.5)
    p = x0[:-6*w]''')
s=s.replace('    return np.concatenate([mid','    return corrected, np.concatenate([mid')
p.write_text(s)
p=Path('solution/solve.sh')
s=p.read_text().replace('from inverse import fit_lamp\\n        return fit_lamp(self.optics)','from inverse import reconstruct\\n        gain, self.tissue = reconstruct(self)\\n        return gain').replace('from inverse import restore\\n        return restore(path, mixed, gain)','return path.tissue')
p.write_text(s)
