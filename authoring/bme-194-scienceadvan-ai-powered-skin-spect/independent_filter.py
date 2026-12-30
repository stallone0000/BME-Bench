from pathlib import Path
a=Path(__file__).resolve().parent
src=a/'prebalance/strong_competent_baseline/inverse.py'
s=src.read_text()
p=s.index('    # Estimate the shared')
s=s[:p]+'''    # Separate filter calibration using the paired log spectra. Remove
    # tissue variation independently per spectral arm, since they see
    # different sites. The common-mode lamp error cancels in the ratio.
    from scipy.optimize import least_squares
    blocks = np.zeros((100,10))
    blocks[:46,:5] = opt['basis'][:46]
    blocks[46:,5:] = opt['basis'][46:]
    template = opt['filter'] - blocks@np.linalg.lstsq(blocks,opt['filter'],rcond=None)[0]
    ok = valid[:h]&valid[h:]
    diff = logy[:h]-logy[h:]
    # Smooth each residual against the projected tissue modes with Tukey weights.
    theta = diff@np.linalg.pinv(blocks.T)
    for _ in range(3):
        residual = diff-theta@blocks.T
        wt = ok*np.maximum(0,1-(residual/.15)**2)**2
        gram = blocks.T@(wt[...,None]*blocks)
        theta = np.linalg.solve(gram+1e-4*np.eye(10),((wt*diff)@blocks)[...,None])[...,0]
    residual = diff-theta@blocks.T
    raw = opt['pilot'] + ((residual*wt)@template)/(wt@(template**2)+1e-8)
    col = np.median(raw,axis=0)
    se = np.maximum(.005,1.86*np.median(abs(raw-col),axis=0)/np.sqrt(h))
    def errors(q):
        return np.r_[(q-opt['pilot'])/opt['pilot_sd'],(q-col)/se,np.diff(q,2)/.02]
    filter_est = least_squares(errors,opt['pilot'],loss='soft_l1').x
''' +s[p:]
s=s.replace('    from scipy.ndimage import gaussian_filter\n    from scipy.optimize import least_squares','    from scipy.ndimage import gaussian_filter')
s=s.replace('np.stack([d,strain]), bias','np.stack([d,strain]), bias, filter_est')
s=s.replace('base, d0, bias = initialize','base, d0, bias, drift0 = initialize')
s=s.replace("    drift0 = gaussian_filter1d(opt['pilot'],.85)\n",'')
s=s.replace('np.zeros(6*w)','np.zeros(5*w)').replace('[:-6*w]','[:-5*w]').replace('[-6*w:-w]','[-5*w:]')
s=s[:s.index('        drift = vector')]+s[s.index('        d = d0'):]
s=s[:s.index('        dq = (drift')]+s[s.index('        loss += .5*np.sum((beta'):]
s=s.replace(',gf]',']').replace('    shift_scale = np.array([[.008],[.014]])\n    filter_scale = .00033\n','')
(a/'a-controls/strong_competent_baseline/inverse.py').write_text(s)
