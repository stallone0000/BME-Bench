from pathlib import Path
root=Path(__file__).resolve().parents[1]
s=(root/'final/profiles.py').read_text()
s=s.replace('    tilt = rng.uniform', '''    if regime == 3:
        # Respiratory settling. Early motion obscures long-axis morphology.
        # A short-axis zoom is most informative late in a continuous sweep.
        obscured = np.array([.05,.08,.05,.36,.46])
        for d,p,j in np.ndindex(4,3,4):
            if j<2:
                clarity = .09 if d<2 else .52
            elif j in scout:
                clarity = .72 if d<2 else .87
            elif p!=2:
                clarity = .22
            else:
                clarity = 1.
                if d>=2:
                    emit[d,p,j] = .06*emit[d,p,j]+.94*np.eye(3,5)[:,None,:]
            emit[d,p,j] = clarity*emit[d,p,j]+(1-clarity)*obscured
            if j==scout[1]:
                seconds[d,p,j] -= 2.5*speed
    tilt = rng.uniform''')
s=s.replace('    lag = rng.uniform','''    if regime == 3:
        j = 5-scout[1]
        slip_emit[2:,2,j] = .78*emit[2:,2,j]+.22*slip_emit[2:,2,j]
    lag = rng.uniform''')
s=s.replace('Compressed scanning window','Short breath hold after delayed respiratory settling')
(root/'recovery/profiles.py').write_text(s)
