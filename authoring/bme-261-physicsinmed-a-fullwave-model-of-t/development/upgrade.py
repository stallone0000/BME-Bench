from pathlib import Path
s=Path('var1.1-2.py').read_text()
s=s.replace('    k = np.arange(2*n)\n','').replace('range(21)','range(23)').replace('  2/',' 3.5/').replace('max(.013,.18','max(.011,.14').replace('wt = 1.1','wt = .76')
s=s.replace('        energy = np.sum(np.minimum(r*r,16),axis=1)/np.maximum(1,valid.sum(1))','''        if it >= 3:
            cycles = iv[:,1::2]*(1e9/hertz)
            slip = (abs(r[:,1::2]) > 7) & (abs(abs(r[:,1::2])-cycles) < 5)
            z[:,1::2][slip] = 0
            r[:,1::2][slip] = 0
        energy = np.sum(np.minimum(r*r,16),axis=1)/np.maximum(1,valid.sum(1))''').replace('3.25,9','2.75,9')
s=s.replace('        x = solve','''        x = solve''')
Path('up.py').write_text(s)
s=s.replace('wt = .76/(smooth**2 + np.maximum(excess,0)**2)','''wt = 1.2/(smooth**2 + np.maximum(excess,0)**2)
            if it >= 14:
                wt[excess > .04] *= .15''').replace('w = 3.5/', 'w = (4 if it < 15 else 1.5)/')
Path('up2.py').write_text(s)
