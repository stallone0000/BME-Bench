class Controller(ExoPolicy):
    def __init__(self):
        super().__init__()
        self.last=np.zeros(4)
        self.cmd=np.zeros(2)
        self.diff=[]

    def estimate(self,f):
        z=f['enc']
        if f['optic'] is not None:
            if f['k']<120:
                self.diff.append(z[:2]-f['optic'][:2])
                self.bias=np.mean(self.diff,0)
            self.last=f['optic']
        else:
            z=z-np.r_[self.bias,0.,0.]
            smooth=np.array([.8,.8,.58,.58])
            self.last+=smooth*np.nan_to_num(z-self.last)
        return self.last

    def drive(self,f,state,nominal):
        if f['k']<300:
            return nominal.clip(-.90,.90)
        self.cmd=np.clip(nominal,self.cmd-.395,self.cmd+.395).clip(-.88,.88)
        return self.cmd
