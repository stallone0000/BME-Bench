from pathlib import Path
p=Path('filters.py')
s=Path(__file__).with_name('v8.py').read_text()
s=s.replace('self.confidence = 0.', 'self.confidence = 0.\n        self.history = np.zeros(len(self.positions))')
s=s.replace('self.confidence = min(1.,self.confidence+.2)','''self.history = .6*self.history+.4*self.evidence
            self.confidence = min(1.,self.confidence+.2)''')
s=s.replace('self.confidence *= .68','self.confidence *= .92')
s=s.replace('score = quality*.42 + response/mass - .032*penalty', '''fit = quality*.35 + response/mass
        self.evidence = np.clip(fit-fit.max(),-.16,0)
        score = fit + .72*self.history - .018*penalty''')
s=s.replace('(.018+.055*self.confidence)*np.minimum(abs(self.positions-self.shift),1.)','(.008+.026*self.confidence)*np.minimum(abs(self.positions-self.shift),1.)')
s=s.replace('e > .67*np.trace(out) and self.common','e > .68*np.trace(out) and e > .085*np.linalg.norm(unscaled @ v)')
s=s.replace('min(.065,2.6*self.loss)','min(.063,2.*self.loss)').replace('.34*self.level','.315*self.level').replace('.69*self.trend','.72*self.trend')
p.write_text(s)
