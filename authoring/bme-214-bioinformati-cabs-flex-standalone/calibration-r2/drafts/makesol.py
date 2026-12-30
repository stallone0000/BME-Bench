from pathlib import Path
p=Path('solution/reduce.inc')
s=p.read_text()
s=s[:s.index('def responses')] + Path(__file__).with_name('response').read_text()+s[s.index('class Panel'):]
s=s.replace('self.x = x','self.x = x\n        self.raw = contacts')
s=s.replace('self.dose = .032**-2 / (2*len(bias))','self.dose = .008**-2 * np.array([1/(2*len(bias)),16/(2*len(bias)+1)])')
s=s.replace('for p,J,a,da in responses(base,bias):','for p,J,a,da,kind in responses(base,bias,contacts,len(x[0])):').replace('])/(2*len(bias)+1)','])/(4*len(bias)+2)').replace('self.dose*np','self.dose[kind]*np').replace('self.dose*(','self.dose[kind]*(')
s=s.replace('(p,J,z,dz)','(p,J,z,dz,kind)').replace('responses(w,self.b[:,ids])','responses(w,self.b[:,ids],self.raw[ids],self.x.shape[1])')
s=s.replace('range(15)','range(18)')
p.write_text(s)
