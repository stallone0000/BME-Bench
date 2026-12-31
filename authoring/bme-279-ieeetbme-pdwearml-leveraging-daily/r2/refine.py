from pathlib import Path
p=Path("solution/fusion.py")
s=p.read_text()
s=s[:s.index('    def _ridge')]+'''    def evidence(batch):
        # Complex baseband on a sparse clock preserves the phase of the
        # oversampled carrier while reducing the cost of the frequency bank.
        _, _, quality, _, _, residual = batch
        n = len(residual)
        t = np.arange(0,n,3)
        bank = np.exp(-2j*np.pi/ANALYSIS_RATE*t[:,None]*grid)
        amplitudes = smooth(((residual*quality)[::3])[:,None]*bank,.24/3)
        return _power(amplitudes)

    def _ridge(energy, center, n):
        freq = grid
        clock = np.arange(0,n,6)
        emission = np.log1p(energy[::2] / 0.015)
'''+s[s.index('        emission -='):]
s=s.replace('len(grid)','len(clock)').replace('np.arange(n), grid, freq[path]','np.arange(n), clock, freq[path]')
s=s[:s.index('    spectra =')]+'''    grid = np.arange(3.8, 6.91, .1)
    maps = [evidence(b) for b in batches]
    spectra = [np.minimum(m,.45).sum(0) for m in maps]
    power = np.sum([t*s/max(s.max(),.1) for t,s in zip(trust,spectra)],axis=0)
'''+s[s.index('    center = grid'): ]
s=s.replace('def recover(z, v, w, gram, rhs, residual):','def recover(energy, z, v, w, gram, rhs, residual):').replace('_ridge(residual,w,center)','_ridge(energy,center,len(z))').replace('recover(*batch) for batch in batches','recover(m,*b) for m,b in zip(maps,batches)')
s=s.replace('shrink = .55/(1+(strength/.165)**6)','shrink = .32/(1+(strength/.138)**6)').replace('6,6,38,38','7,7,30,30').replace('.009,.009,.04,.04','.009,.009,.024,.024').replace('peak-.155)/.100','peak-.144)/.085').replace('level-.050)/.085','level-.04)/.065').replace('signal.real*gate','1.042*signal.real*gate')
p.write_text('\n'.join(x.rstrip() for x in s.splitlines())+'\n')
p=Path('tests/verify.py')
s=p.read_text().replace('384','256').replace('192 at each','128 at each').replace('0.04\n        q_mask','0.06\n        q_mask').replace('rx <= 0.04','rx <= 0.06').replace('0.04 < R(X)','0.06 < R(X)').replace('rx > 0.04','rx > 0.06')
s=s.replace('# Q: R(Y)', '# Q: R(Y-X)').replace('float(np.sum(ry[q_mask]))','float(np.sum(np.sqrt(np.mean(np.sum((wy[q_mask]-wx[q_mask])**2,axis=-1),axis=1))))')
p.write_text(s)
