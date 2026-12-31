from pathlib import Path
p=Path('filters.py')
s=Path(__file__).with_name('v7.py').read_text()
s=s.replace('self.confidence = 0.', 'self.confidence = 0.\n        self.loss = 0.')
s=s.replace('self.confidence = min(1.,self.confidence+.3)', '''self.confidence = min(1.,self.confidence+.2)
        else:
            self.confidence *= .68''')
s=s.replace('(.022+.12*self.confidence)*np.minimum(abs(self.positions-self.shift),1.5)**2','(.018+.055*self.confidence)*np.minimum(abs(self.positions-self.shift),1.)')
s=s.replace('if mass>120*self.floor and 0 < np.sum(r*clean)<.035*mass:', '''lost = np.trace(r @ clean @ r)/mass
        if mass>120*self.floor:
            self.loss += .08*(np.clip(lost,0,.04)-self.loss)
        if mass>120*self.floor and 0 < np.sum(r*clean)<.035*mass:''')
s=s.replace('1.024*self.level + .78*self.trend', '(1.014+min(.065,2.6*self.loss))*self.level + .69*self.trend')
s=s.replace('(.07+.32*self.level)','(.07+.34*self.level)').replace('.29*np.clip(consistent/(.045+.105*self.level)', '.27*np.clip(consistent/(.045+.115*self.level)')
p.write_text(s)
