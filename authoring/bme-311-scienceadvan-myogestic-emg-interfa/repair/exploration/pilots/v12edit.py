from pathlib import Path
p=Path('filters.py')
s=Path(__file__).with_name('v11.py').read_text()
s=s.replace('self.scale =', '''# Fewer statistically independent fields give noisier energy measurements.
        self.spread = 1.7 / np.sqrt(self.groups.sum(axis=1))
        self.scale =''')
s=s.replace('(.07+.32*self.level)','(.07+.32*self.level*self.spread)').replace('(.045+.115*self.level)','(.045+.115*self.level*self.spread)').replace('(.02+.20*self.level)','(.02+.21*self.level*self.spread)').replace('+.75*self.trend', '+.69*self.trend/self.spread')
s=s.replace('1.013+min(.064,2.8*self.loss)', '1.012+min(.065,2.7*self.loss)')
s=s.replace('self.trend = .45*self.trend', 'self.trend = .45*self.trend')
s=s.replace('self.common = cov[quiet].mean() > .18*self.floor','self.common = cov[quiet].mean() > .18*self.floor')
p.write_text(s)
