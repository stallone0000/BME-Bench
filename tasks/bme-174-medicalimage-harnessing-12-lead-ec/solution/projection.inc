    def kernels(self, c):
        # Deposit element coefficients into nodal lead fields, then transport
        # covectors back through the source-oriented tissue operator.
        h = np.einsum(
            'lek,ekj->lej', self.dr, self.dxyz)
        h = np.concatenate((h, -h.sum(axis=2,keepdims=True)),axis=2)
        body = np.zeros((10,len(c['xyz'])))
        for a,b in zip(body,h):
            np.add.at(a,self.tetra,b)
        lead = np.vstack((body[0]-body[1],body[2]-body[1],
                          body[4:]-body[:3].mean(0))) * c['scale']
        history = [lead]
        for _ in range(100,450,20):
            history.append(history[-1] @ self.geometry.S)
        return np.stack(history)[np.searchsorted(np.arange(100,450,20),c['time'],side='right')]

    def predict(self, case, baseline, response):
        duration = baseline + case['level'][:,None]*response
        pos = (duration-150)/3
        row = np.minimum(pos.astype(int),99)[:,:,None]
        age = (case['time']-case['lat'][:,:,None]).clip(0,599)
        a = case['table'][row,age]
        b = case['table'][row+1,age]
        vm = a+(pos[:,:,None]-row)*(b-a)
        return np.einsum('tln,bnt->blt',self.kernels(case),vm)
