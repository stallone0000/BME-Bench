from pathlib import Path
p=Path('filters.py')
s=Path(__file__).with_name('v4.py').read_text()
s=s.replace('self.floor = np.median(self.noise)','''self.floor = np.median(self.noise)
        self.common = cov[quiet].mean(0).mean() > self.floor''')
s=s.replace('self.center = np.diag(good)-np.outer(good,good)/good.sum()', '''self.center = np.diag(good)-self.common*np.outer(good,good)/good.sum()
        raw_b = self.bank * good
        self.reject = np.diag(good) - raw_b.transpose(0,2,1) @ np.linalg.solve(
            raw_b @ raw_b.transpose(0,2,1) + np.eye(len(self.digit))*self.scale*.002,raw_b)''')
s=s.replace('        q = self.center @ q @ self.center\n        unscaled = q','''        unscaled = q
        q = self.center @ q @ self.center''')
s=s.replace('r = self.resid[k]\n        out = r @ clean @ r','''r = self.reject[k]
        unscaled = (unscaled - np.eye(32)*self.floor) * np.outer(self.gain,self.gain)
        out = r @ unscaled @ r''')
s=s.replace('e = v @ clean @ v','e = v @ unscaled @ v').replace('vec = clean @ v','vec = self.center @ (unscaled @ v)').replace('if e > .038*mass + 5*self.floor and np.max(v*v)<.55:', 'if e > .045*mass + 6*self.floor and np.max(v*v)<.40:')
s=s.replace('1-.90*excess','1-.87*excess').replace('-.17)/np.maximum(.99-reference-.17','-.22)/np.maximum(.99-reference-.22')
s=s.replace('(.085+.22*self.level)','(.07+.32*self.level)').replace('.19 + .36','.14 + .35').replace('.21,.87','.17,.87').replace('.22*np.clip(consistent/(.04+.09*self.level)', '.29*np.clip(consistent/(.045+.105*self.level)').replace('.70*self.level','.63*self.level')
s=s.replace('1.025*self.level + .57*self.trend','1.04*self.level + .68*self.trend')
p.write_text(s)
