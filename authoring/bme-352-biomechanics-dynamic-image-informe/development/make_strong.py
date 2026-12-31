import sys
s=open(sys.argv[1]).read()
s=s[:s.index('    # Start')] + '''    # Graduated robust joint regression.
    if step < 2:
        return np.minimum(1.,1.345/np.maximum(abs(r),1e-10))
    return 1/(1+(r/2.385)**2)


''' + s[s.index('def fit'):]
s=s.replace('np.minimum(r*r,10.)','2.385**2*np.log1p((r/2.385)**2)')
open('strong.py','w').write(s)
