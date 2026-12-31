from pathlib import Path
s=Path('unrefined.py').read_text()
s=s.replace('    # Last parameter','    # Parameter 20').replace('switched,axes,scale):','switched,axes,scale,start=None):').replace('    if not missing:\n        orient','    if start is not None:\n        x[:] = start\n    elif not missing:\n        orient').replace('loops = 6 if missing else 9','loops = 5 if start is not None else (6 if missing else 9)').replace('        ct,st =','        if start is not None:\n            influence = .060\n        ct,st =')
s=s.replace('    amp = 1.', '''    # Re-register with the discrete state resolved to prevent a contact
    # artifact from distorting timing and background repolarization.
    prior[21:23] = x[21:23]
    scale[:2] = np.where(abs(x[21:23])>.05,.021,.002)
    scale[2] = .019 if not first else .026
    _,x,_ = fit(ref[p],y,valid,ids,prior,h,first,missing,age,
                False,axes,scale,x)
    x[23] = np.clip(.78*x[23],-.042,.042)
    x[24] = np.clip(x[24],-.11,.11)
    amp = 1.''')
s=s.replace('    scale = np.array([.098,.098,.035,.073])','    scale = np.array([.092,.092,.026,.073])').replace('scale[2:] = .025,.057','scale[2:] = .018,.057')
s=s.replace('    return out\n\n\n\n\n','    return out\n\n\n')
Path('../../../tasks/bme-180-naturemachin-cardiac-health-assess/solution/estimator.py').write_text(s)
