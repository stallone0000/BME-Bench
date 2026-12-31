from pathlib import Path
src=Path(__file__).resolve().parents[1]/'a-controls/r1_winner'
s=(src/'utils_watch.py').read_text().split('def _remove_cycle_locked')[0]
s=s.replace('    samples = np.column_stack((x, y, z, ACCW2))','''    with np.errstate(invalid="ignore"):
        record = _window_features(x, y, z, ACCW2, windowsize, overlapping, fs)
    samples = record['signal'][:, :3]''')
s=s[:s.index('    # Magnitude')]+'''    # Fit the contact plane to the two overtones. Limit the leverage of
    # impulsive ringing using energy above the second harmonic.
    h = band(7.7, 15.2, .75)
    shocks = band(14.5, 23, 1.2)
    impact = np.sqrt(smooth(np.sum(abs(shocks)**2, axis=1), .07))
    reliability = 1 / (1 + (impact / max(.095, 1.65*np.median(impact)))**5)
    cov = smooth((h[:,:,None]*h[:,None,:].conj()).real * reliability[:,None,None], .24)
    eig, vec = np.linalg.eigh(cov)
    normal = vec[:,:,0]
    contrast = np.maximum(0, eig[:,1] - 2*eig[:,0])
    confidence = contrast/(contrast+.005)
    record.update(fund=band(3.59, 8.05, .55), high=h, normal=normal,
                  confidence=confidence, reliability=reliability)
    return record
'''
s=s.replace('find_peaks, ','')
Path('separation.py').write_text(s)
s=(src/'activity_combination_loader.py').read_text()
Path('fusion.py').write_text('''
def reconstruct(self, merged):
    from scipy.signal import lfilter, resample_poly
    from scipy.linalg import solveh_banded
    from scipy.ndimage import maximum_filter1d
    from utils_watch import ANALYSIS_RATE, _input_filter, smooth

    def _power(x):
        return (x.conj() * x).real

'''+''.join('    '+l+'\n' for l in (s[s.index('def _fit'):s.index('def _contact')]+s[s.index('def _ridge'):s.index('def _transverse')]).splitlines()))
