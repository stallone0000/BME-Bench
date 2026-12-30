    def reset(self):
        self.state = None

    def forecast(self, request):
        import numpy as np
        from fit import estimate
        from core import evolve
        hist = request.past_transitions
        if self.state is None or len(hist) in (352,398):
            y = np.array([h.next_observation[0] for h in hist])
            u = np.array([h.executed_action for h in hist])*[1.25,10.]
            for i,h in enumerate(hist):
                if h.pre_observation[11]==0:
                    u[i,1]+=60*h.pre_observation[12]
            self.p = estimate(y,u)
            self.state = evolve(self.p,None,0,u)[-1].copy()
        else:
            h = hist[-1]
            u = np.array([h.executed_action])*[1.25,10.]
            if h.pre_observation[11] == 0:
                u[0,1] += 60*h.pre_observation[12]
            self.state = evolve(self.p,self.state,len(hist)-1,u)[-1].copy()
        clock = request.current_observation
        delay = round(36*clock[11])
        self.order = np.array(request.candidate_actions)
        profile = np.zeros((25,48,2))
        profile[:,0] = self.order*[1.25,10.]
        profile[:,delay,1] += 60*clock[12]
        z = evolve(self.p,self.state,len(hist),profile)
        self.plasma = z[:,:,3]/1.86
        return PointForecast(torch.from_numpy(z[:,:24,12]/1.86))
