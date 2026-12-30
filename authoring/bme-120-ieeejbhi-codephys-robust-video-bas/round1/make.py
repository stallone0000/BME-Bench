from pathlib import Path
s=Path('solution/reconstruction.py').read_text()
h=s[s.index('def harmonic'):s.index('def measure')].replace('w, lag):','w, H):').replace('    H = persistence(np.eye(300), lag)\n','')
a=s[:s.index('def separate')].replace('from scipy.ndimage import gaussian_filter1d','from scipy.ndimage import maximum_filter1d')
Path('solution/reconstruction.py').write_text(a+h+s[s.index('def local_rates'):])
