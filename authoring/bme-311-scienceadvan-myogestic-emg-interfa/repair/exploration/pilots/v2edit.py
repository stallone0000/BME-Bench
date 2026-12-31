from pathlib import Path
p=Path('filters.py')
s=p.read_text().replace('self.shift = 0.', '''self.shift = 0.
        self.gain = np.ones(32)
        self.trend = np.zeros(4)
        self.prev = np.zeros(4)''')
s=s.replace('self.match =', '''self.resid = self.center - b.transpose(0,2,1) @ np.linalg.solve(gram+np.eye(len(self.digit))*reg*.12,b)
        self.match =''')
s=s.replace('q = self.center @ q @ self.center','q = self.center @ q @ self.center\n        unscaled = q')
s=s.replace('clean = q-self.center*self.floor','''clean = (q-self.center*self.floor)*np.outer(self.gain,self.gain)''')
s=s.replace('        mass = max(np.trace(clean),self.floor*16)','''        k, power = self.register(clean)
        mass = max(np.trace(clean),self.floor*16)
        r = self.resid[k]
        out = r @ clean @ r
        # Regress out a coherent source seen in the orthogonal complement.
        if np.trace(out) > .032*mass+4*self.floor:
            v = out[np.argmax(out.diagonal())]
            v = out @ v
            v /= max(np.linalg.norm(v),1e-12)
            e = v @ clean @ v
            if e > .028*mass + 4*self.floor:
                vec = clean @ v
                clean -= np.outer(vec,vec)/e
                k,power = self.register(clean)
                mass = max(np.trace(clean),self.floor*16)
        if np.trace(clean)>12*self.floor:
            self.shift = self.positions[k]
        r = self.resid[k]
        if mass>80*self.floor and np.sum(r*clean)<.035*mass:
            grad = (r*clean).sum(1)
            delta = grad/(np.maximum(clean.diagonal(),0)+mass*.018)
            self.gain *= 1.-.14*np.clip(delta,-.12,.12)
            self.gain = np.clip(self.gain/self.gain.mean(),.70,1.5)
        return self.decode(k,power,clean,mass)

    def register(self,clean):
        mass = max(np.trace(clean),self.floor*16)''')
s=s.replace('        if np.trace(clean)>8*self.floor:\n            self.shift = self.positions[k]', '''        return k, power[k]

    def decode(self,k,power,clean,mass):''').replace('.45*power[k]', '.45*power')
s=s.replace('instant = np.sqrt(np.maximum(raw,0))','''uncertainty = self.floor * (self.groups @ (dual**2).sum(1)) / np.maximum(np.diag(cross),.01)
        instant = np.sqrt(np.maximum(raw-.55*uncertainty,0))''')
s=s.replace('diff = abs(instant-self.level)','''innovation = instant-self.level
        diff = abs(innovation)
        consistent = innovation*(self.prev-self.level)
        self.prev = instant''').replace('alpha = np.where(instant', '''alpha += .28*np.clip(consistent/(.04+.09*self.level)**2,0,1)
        alpha = np.minimum(alpha,.9)
        alpha = np.where(instant''').replace('self.level += alpha*(instant-self.level)\n        goal = 1.025*self.level','''self.trend = .45*self.trend+.55*np.clip(alpha*innovation,-.16,.16)
        self.level += alpha*innovation
        goal = 1.035*self.level + .65*self.trend''')
p.write_text(s)
