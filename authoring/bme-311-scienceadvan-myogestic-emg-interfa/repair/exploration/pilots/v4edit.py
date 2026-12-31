from pathlib import Path
p=Path('filters.py')
s=Path(__file__).with_name('v3.py').read_text()
s=s.replace('self.shift = 0.', '''self.fields = (self.groups @ (self.bank**2))
        self.shift = 0.''')
s=s.replace('ratio = h / (self.hf + .02*diag)','''ratio = h / np.maximum(self.hf + .02*diag,1e-10)
        expected = self.level**2 @ self.fields[np.argmin(abs(self.positions-self.shift))]
        missing = (diag < 2.8*self.floor) & (expected > 15*self.floor)
        ratio += missing*20''')
s=s.replace('if e > .048*mass + 6*self.floor:', 'if e > .038*mass + 5*self.floor and np.max(v*v)<.55:')
s=s.replace('        observed = self.groups @ ((dual @ clean)*dual).sum(1)','''        projected = dual @ clean @ dual.T
        observed = self.groups @ np.diag(projected)''')
s=s.replace('        instant = np.sqrt(np.maximum(raw-.18*uncertainty,0))','''        # A common interferer is nearly rank one even after demixing.
        # Retain independent evidence within each recruitment territory.
        energy = np.maximum(observed,1e-12)
        purity = np.diag(self.groups @ (projected**2) @ self.groups.T) / energy**2
        transfer_purity = np.diag(self.groups @ ((response @ response.T)**2) @ self.groups.T)
        reference = transfer_purity/np.maximum(weights.sum(1)**2,1e-15)
        excess = np.clip((purity-reference-.17)/np.maximum(.99-reference-.17,.05),0,1)
        instant = np.sqrt(np.maximum(raw-.24*uncertainty,0))*(1-.90*excess)''')
s=s.replace('self.gain/self.gain.mean())**.986','self.gain/self.gain.mean())**.965')
s=s.replace('.20*np.clip(consistent','.22*np.clip(consistent').replace('.50*self.trend','.57*self.trend').replace('1.033*self.level','1.025*self.level')
p.write_text(s)
