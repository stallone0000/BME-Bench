from pathlib import Path
s=Path('pilot/recover.py').read_text()
s=s.replace('for i in range(5):','''for i in range(4):''').replace('out = np.clip(out-error+.45*error[::-1]*(out[::-1]==0),0.,2.5)*mask','''# Projected gradients of intensity, section and full-ray errors.
            ray_error = self.AT(self.A(error))
            weight = self.AT(self.A(np.ones_like(error)*mask))
            step = error + .33*(error-error[::-1]) + 2.5*ray_error/weight.clip(1.)
            out = np.clip(out-.68*step,0.,2.5)*mask''')
s=s.replace('for i in range(4):','weight = self.AT(self.A(np.ones_like(out)*mask))\n        for i in range(5):').replace('            weight = self.AT(self.A(np.ones_like(error)*mask))\n','')
Path('trial/recover.py').write_text(s)
