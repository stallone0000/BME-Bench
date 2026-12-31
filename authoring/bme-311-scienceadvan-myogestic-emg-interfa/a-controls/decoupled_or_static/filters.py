class Controller:
    def __init__(self,records,targets):
        self.mu = records.mean(0)
        self.sd = records.std(0)+1e-8
        self.offset = targets.mean(0)
        x = (records-self.mu)/self.sd
        self.coef = np.linalg.solve(x.T@x+np.eye(x.shape[1])*20,x.T@(targets-self.offset))
        self.prev = np.zeros(4)

    def step(self,record):
        d = np.clip((record-self.mu)/self.sd@self.coef+self.offset,0,1)
        d *= min(1,2.6/max(d.sum(),1e-12))
        v = d-self.prev
        self.prev += v * min(1,.2/max(abs(v).max(),1e-12))
        return self.prev.copy()
