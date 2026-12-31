from pathlib import Path
p=Path('filters.py')
s=Path(__file__).with_name('v6.py').read_text()
s=s.replace('cov[quiet].mean(0).mean() > self.floor','cov[quiet].mean(0).mean() > .18*self.floor')
s=s.replace('self.shift = 0.', 'self.shift = 0.\n        self.confidence = 0.')
s=s.replace('        r = self.reject[k]', '''        previous = np.argmin(abs(self.positions-self.shift))
        r = self.reject[previous if self.confidence>.5 else k]''')
s=s.replace('            if e > .045*mass + 6*self.floor and np.max(v*v)<.40:', '''            if (e > .022*mass + 6*self.floor and np.max(v*v)<.42 and
                    e > .67*np.trace(out) and self.common):''')
s=s.replace('                clean -= np.outer(vec,vec)/e', '''                clean -= np.outer(vec,vec)/(e+self.floor)''')
s=s.replace('            self.shift = self.positions[k]', '''            self.shift = self.positions[k]
            self.confidence = min(1.,self.confidence+.3)''')
s=s.replace('.021*np.minimum(abs(self.positions-self.shift),1)', '(.022+.12*self.confidence)*np.minimum(abs(self.positions-self.shift),1.5)**2')
s=s.replace('1.04*self.level + .68*self.trend', '1.024*self.level + .78*self.trend')
p.write_text(s)
