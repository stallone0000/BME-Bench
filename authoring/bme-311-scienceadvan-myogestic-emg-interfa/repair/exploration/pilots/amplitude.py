from pathlib import Path
import os
s=Path('repair/formatted.py').read_text()
s=s.replace('''        mass = max(np.trace(clean), self.floor * 16)
        """Score nonnegative mixtures and penalize discontinuities in pose and placement."""''','''        """Score nonnegative mixtures and penalize discontinuities in pose and placement."""
        mass = max(np.trace(clean), self.floor * 16)''')
s=s.replace('1.012 + min(0.065, 2.7 * self.loss)','1.007 + min(0.080, 0.80 * np.sqrt(self.loss))')
s=s.replace('0.75 * self.trend','0.75 * self.trend / self.spread')
s=s.replace('# Limit compensation to measured residual power.', '# Track the fraction of energy lost to spatial mismatch.')
(Path(os.environ['t'])/'solution/filters.py').write_text(s)
