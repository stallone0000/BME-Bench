from pathlib import Path
p=Path('leapCT.py')
s=p.read_text().replace('            threshold = np.maximum(0.043, 4.0 * self.sigma)','            threshold = (np.maximum(0.026, 3.5 * self.sigma) if debias\n                         else np.maximum(0.043, 4.0 * self.sigma))')
p.write_text(s)