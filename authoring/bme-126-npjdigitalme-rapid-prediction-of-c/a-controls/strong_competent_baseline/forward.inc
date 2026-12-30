    def propagate(self, sample):
        leads = self.case['leads']
        active = np.flatnonzero(sample['a'][:,0].numpy())
        focus, = np.setdiff1d(active,leads)
        wall = Field(self.case,self.coeff)
        slow = sample['regions'].numpy()**-.5
        maps,self.risk,self.program = wall.plan(focus,slow,self.recovery)
        return maps

    def select(self, maps):
        return self.case['leads'][self.risk.argmin()]


from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.special import expit


class Field:
    def __init__(self,c,B):
        self.c,self.B = c,B
        self.F = c['fractions']
        self.n = len(self.F)
        self.i,self.j = c['edges'].T
        ids = np.arange(len(B))
        self.G = csr_matrix((np.r_[ids,ids],(np.r_[self.i,self.j],np.r_[self.j,self.i])),
                            shape=(self.n,self.n))
        self.order = self.G.data.copy()
        self.G.data = np.empty(len(self.order))
        self.index = np.zeros((self.n,self.n),dtype=np.int32)
        self.index[self.i,self.j] = self.index[self.j,self.i] = ids
        self.nodes = np.arange(self.n)

    def update(self,base,load):
        self.G.data[:] = (base*(1+.5*(load[self.i]+load[self.j])))[self.order]

    def plan(self,focus,s,g):
        c = self.c
        scale = self.F@g
        base = self.B@s
        self.G.data[:] = base[self.order]
        rest = 6+dijkstra(self.G,indices=focus)
        maps = [rest]
        scores,choices = [],[]
        cap,initial,recharge = c['budget']
        for lead,cost,latency in zip(c['leads'],c['cost'],c['delay']):
            # Share only prefixes with identical delivered pulses.
            cache = {(): (np.zeros(self.n),rest)}
            best = np.inf
            for k,program in enumerate(c['modes']):
                remaining = initial
                for dt,high in zip(c['cycle'],program):
                    remaining = min(cap,remaining+dt*recharge)-cost*(1+1.5*high)
                    if remaining < 0:
                        break
                else:
                    fields = []
                    key = ()
                    for gap,high in zip(c['cycle'],program):
                        memory,t = cache[key]
                        key += (high,)
                        if key not in cache:
                            z = .45*memory+.55*expit((c['apd']+t-gap)/24)
                            self.update(base,z*scale)
                            x,y = dijkstra(self.G,indices=[focus,lead])
                            cache[key] = z,6+np.minimum(x,y+latency*(1-.8*high))
                        fields.append(cache[key][1])
                    peak = np.max(fields,axis=1)
                    risk = .6*peak.mean()+.4*peak.max()
                    if risk<best:
                        best,choice,avg = risk,k,np.mean(fields,axis=0)
            scores.append(best)
            choices.append(choice)
            maps.append(avg)
        return np.array(maps),np.array(scores),np.array(choices)
