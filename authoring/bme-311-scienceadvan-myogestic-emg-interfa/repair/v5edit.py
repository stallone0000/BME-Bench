from pathlib import Path
p=Path('filters.py')
s=Path(__file__).with_name('v4.py').read_text()
s=s.replace('self.center = np.diag(good)-np.outer(good,good)/good.sum()', 'self.center = np.diag(good)')
s=s.replace('unscaled = q','''# Limit common interference without eliminating its spatial contrast.
        common = (~mask).astype(float)
        field = q @ common
        if common @ field > 10*np.trace(q):
            q -= np.outer(field,field)/(common@field)''')
s=s.replace('if e > .038*mass + 5*self.floor and np.max(v*v)<.55:', 'if e > .035*mass + 5*self.floor and np.max(v*v)<.51:')
s=s.replace('.17)/np.maximum(.99-reference-.17,.05)', '.23)/np.maximum(.99-reference-.23,.05)').replace('1-.90*excess','1-.84*excess')
s=s.replace('self.level += alpha*innovation','self.level += alpha*innovation')
s=s.replace('(.085+.22*self.level)','(.07+.31*self.level)').replace('.19 + .36','.15 + .34').replace('.21,.87','.18,.87').replace('.22*np.clip(consistent/(.04+.09*self.level)', '.27*np.clip(consistent/(.045+.105*self.level)').replace('.70*self.level','.60*self.level')
s=s.replace('1.025*self.level + .57*self.trend','1.03*self.level + .60*self.trend')
s=s.replace('self.shift = self.positions[k]','self.shift = self.positions[k]')
p.write_text(s)
