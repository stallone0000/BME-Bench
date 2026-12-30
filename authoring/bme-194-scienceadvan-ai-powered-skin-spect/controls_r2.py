from pathlib import Path
import shutil
a = Path(__file__).resolve().parent
t = a.parents[1]/'tasks'/a.name
for name in ['strong_competent_baseline','decoupled_or_static','probe']:
    c = a/'a-controls'/name
    for file in (t/'solution').iterdir():
        shutil.copyfile(file,c/file.name)
    p=c/'inverse.py'
    s=p.read_text()
    if name=='strong_competent_baseline':
        # Robust multiscale two-stage registration using apparent total haemoglobin.
        pos=s.index('    u = (y-d)')
        s=s[:pos]+'''    from scipy.ndimage import gaussian_filter
    from scipy.optimize import least_squares
    strain = gaussian_filter1d(opt['strain'],1.)
    for sigma in (1.,.48):
        blood = gaussian_filter(p[...,2:4].sum(-1), (sigma,.55))
        def residual(v):
            trans, stretch = v.reshape(2,w)
            sample = (y+trans+stretch*(2*y/(h-1)-1)).clip(0,h-1)
            lo = sample.astype(int)
            aligned = blood[lo,x]+(sample-lo)*(blood[(lo+1).clip(max=h-1),x]-blood[lo,x])
            return np.r_[((aligned-blood[h:])/.019).ravel(),
                         (trans-track)/opt['track_sd'], (stretch-opt['strain'])/opt['strain_sd'],
                         np.diff(trans,2)/.16, np.diff(stretch,2)/.09]
        fit = least_squares(residual,np.r_[d,strain],loss='soft_l1',max_nfev=13)
        d,strain = fit.x.reshape(2,w)
''' +s[pos:]
        s=s.replace(']), d, bias',']), np.stack([d,strain]), bias').replace("    d0 = np.stack([d0, gaussian_filter1d(opt['strain'],1.)])\n","")
        s=s.replace('np.zeros(8*w)','np.zeros(6*w)').replace('[:-8*w]', '[:-6*w]').replace('[-8*w:-3*w]','[-6*w:-w]').replace('[-3*w:-2*w]','[-w:]')
        s=s.replace('d = d0+shift_scale*vector[-2*w:].reshape(2,w)','d = d0')
        s=s[:s.index('        for i,(name,rough)')] + s[s.index('        dq ='):]
        s=s.replace(',gf,(motion*shift_scale).ravel()',',gf')
    if name=='decoupled_or_static':
        # Stationary tissue fit with the dynamic detector and motion model.
        s=s.replace('rate = pars[...,5]/denom','rate = np.zeros_like(M)').replace('g[...,5] = (gd*active*times*(M/denom)).sum(0)','g[...,5] = 0')
        s=s.replace('rate = np.clip(p[...,5:]/np.maximum(p[...,2:3],.045),0.,3.)','rate = np.zeros_like(p[...,5:])')
    p.write_text(s)
