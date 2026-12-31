from pathlib import Path
import os
s=Path('repair/v15.py').read_text().replace('self.shift = 0.0','''self.shift = 0.0
        self.anchor = 0.0
        self.support = 0.0''')
s=s.replace('        clean = (q - self.center * self.floor) * np.outer(self.gain, self.gain)', '''        # Correct electrode gains before referencing, so common subtraction
        # does not mix residual gain errors into the other electrodes.
        unscaled = (unscaled - np.eye(32) * self.floor) * np.outer(self.gain, self.gain)
        clean = self.center @ unscaled @ self.center''')
s=s.replace('        unscaled = (unscaled - np.eye(32) * self.floor) * np.outer(self.gain, self.gain)\n        out', '        out')
s=s.replace('            self.shift = self.positions[k]', '''            self.shift = self.positions[k]
            # Retain an independent, slower reference through quiet intervals.
            # Isolated bursts should not set the prior for the next movement.
            self.anchor += (self.shift-self.anchor) * (1 - .84*self.support)
            self.support = min(1.,self.support+.1)''')
s=s.replace('        k = score.argmax()', '''        score -= .055*self.support*np.minimum(abs(self.positions-self.anchor),1.5)**2
        k = score.argmax()''')
s=s.replace('1.0 - 0.06 * np.clip(delta','1.0 - 0.11 * np.clip(delta').replace('** 0.965','** 0.977')
(Path(os.environ['t'])/'solution/filters.py').write_text(s)
