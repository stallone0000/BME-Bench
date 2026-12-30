class Receiver:
    def __init__(self,view,basis):
        nav = view['nav']
        self.p = np.zeros((len(nav),3))
        self.p[:,0] = np.clip(np.angle((nav*nav[0].conj()).sum((1,2,3))),-1.5,1.5)
        self.p[0] = 0
    def update(self,gen,*args):
        return self.p,np.ones(gen.shape)
