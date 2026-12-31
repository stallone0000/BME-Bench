from pathlib import Path
p=Path('a-controls/strong_competent_baseline/tracker.py')
s=p.read_text()
i=s.index('    if it>=3:')
j=s.index('    JW =',i)
s=s[:i]+s[j:]
i=s.index('def cost_shift')
j=s.index('def fit',i)
s=s[:i]+s[j:]
s=s.replace('    # Block band system for poses with a dense border for the inverse\n    # transmission matrix. Eliminate the poses to solve the calibration.','    # Fit a banded trajectory model with increased distal drift\n    # variance to absorb hysteresis and cross-talk.')
s=s.replace('    if pilot:\n        w[:,6:] = 1/.18**2','    if pilot:\n        w[:,6:] = 1/.18**2\n    else:\n        w[:,6:] = 1/(1/w[:,6:]+.035**2)')
i=s.index('    if pilot:',s.index('    band ='))
j=s.index('def reconstruct',i)
s=s[:i]+'''    return q+S*solveh_banded(band,g.ravel(),lower=True).reshape(n,9)


'''+s[j:]
p.write_text(s.replace('from scipy.ndimage import uniform_filter1d\n',''))
