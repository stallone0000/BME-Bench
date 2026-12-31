

class Controller(Planner):
    """Keep the optimized projected motor planner, calibrate both new streams.
    Use the inertial measurements to track moving gait center with the same
    robust kinematic estimator, falling back to calibrated encoders on loss.
    Fit bilateral recruitment and unload, track demand by exponential smoothing.
    """
    def __init__(self):
        super().__init__()
        self.history=[]
        self.demand=np.ones(2)
        self.features=np.zeros(4)

    def estimate(self, frame):
        k=frame['k']
        if k<300:
            z=super().estimate(frame)
            source=np.r_[.35+.65*np.minimum(abs(z[2:])/2,1),abs(frame['limit']*frame['u'])/15]
            self.features+=.48*(source-self.features)
            self.history.append((z,frame['imu'],self.features.copy(),frame['emg']))
            if k==299:
                x,y,u,a=map(np.array,zip(*self.history))
                self.ig=np.sum((x-x.mean(0))*y,0)/np.sum((x-x.mean(0))**2,0)
                self.ib=y.mean(0)-x.mean(0)*self.ig
                params=np.linalg.lstsq(np.c_[np.ones(len(u)),u],a,rcond=None)[0]
                self.base=params[0]
                self.regress=np.linalg.inv(params[1:3].T)
                self.release=np.clip(-params[3:].diagonal()/params[1:3].diagonal(),.22,.5)
                self.process[10:12,10:12]=np.eye(2)*.0035**2
                self.process[0:2,0:2]+=np.eye(2)*.002**2
            return z
        torque=frame['limit']*frame['u']
        delta=(1-self.retention)*(torque-self.strap)
        self.strap+=delta
        imu=(frame['imu']-self.ib)/self.ig
        enc=(frame['enc']-np.r_[self.offset,0.,0.]-np.r_[self.compliance*self.strap,self.compliance*delta/self.dt])/np.tile(self.scale,2)
        self.motion=self.transition@self.motion
        self.cov=self.transition@self.cov@self.transition.T+self.process
        measured=np.where(np.isfinite(imu),imu,enc)
        # Convert anatomical observations to the filter's sensor units.
        self.noise=np.where(np.isfinite(imu),[.015,.015,.112,.112],[.055,.055,.36,.36])
        measured=measured*np.tile(self.scale,2)+np.r_[self.offset,0.,0.]
        self._observe(measured,False,np.zeros(4))
        self.center=self.motion[10:12].copy()
        z=self._gait(self.motion)[0]+self.body[:2].ravel()
        self.body=self._advance_body(self.body,torque,self.body_jac)
        self.features+=.48*(np.r_[.35+.65*np.minimum(abs(z[2:])/2,1),abs(torque)/15]-self.features)
        active=self.features[:2]*self.demand-self.release*self.features[2:]
        pred=self.base+np.linalg.solve(self.regress,active)
        err=np.nan_to_num(frame['emg']-pred)
        level=self.demand+self.regress@np.clip(err,-.14,.14)/self.features[:2]
        self.demand=np.clip(.80*self.demand+.20*level,.34,1.)
        return z
