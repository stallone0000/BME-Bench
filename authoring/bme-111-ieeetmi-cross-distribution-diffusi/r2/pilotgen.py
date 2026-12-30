from pathlib import Path
s=Path('original/recover.py').read_text()
s=s.replace('(.62,1.,1.)','(.12,1.,1.)').replace('1.6,1.3','2.5,3.2').replace('.008,.004','.007,.002').replace('1.,.55,.23,.12','1.,.5,.25,.125').replace('base = np.sqrt(u) if power==1 else u**(power/2)','''base = np.sqrt(u)
        for _ in range({1.:0,.5:1,.25:2,.125:3}[power]):
            np.sqrt(base,out=base)''')
s=s.replace('[280,350,420,500] if follow else [550,700,850,1100]','[130,170,180,230] if follow else [270,350,410,500]').replace('x0 = dat[\'reference\']','x0 = CTReconstructor.baseline').replace('z = invert(x,h) if stage == 0 else self.material','z = invert(x,h) if stage == 0 else self.material')
s=s.replace('rho = [.0,.24,.13,.07]', 'rho = [.0,.24,.085,.015]').replace('if stage < 3:', 'if stage < 2:').replace('q = (r/(2*scale))**2','q = (r/(2*scale))**2').replace("det.d.ravel()*4.,det.b*.35","det.d.ravel()*3.,det.b*.38").replace('/4.', '/3.').replace('/.35','/.38')
s=s[:s.index('        # Estimate systematic')]+'''        from sampler import Sampler
        if not follow:
            CTReconstructor.baseline = out.copy()
            CTReconstructor.prior = Sampler()
        # Correct the predicted terminal displacement under nonnegativity.
        goal = out.copy()
        for i in range(5):
            u = CTReconstructor.prior.advance(out, mask, 3, 0, 1.5)
            error = u-goal
            out = np.clip(out-error+.45*error[::-1]*(out[::-1]==0),0.,2.5)*mask
'''+s[s.index('    det.d = det.d.clip'):]
s=s.replace("int(h>.14),.75","0,1.5")
Path('pilot/recover.py').write_text(s)
