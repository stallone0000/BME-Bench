    def estimate(self):
        import numpy as np
        return np.median(self.examples[:,:,19:79],axis=1)
# READOUT
    def forward(self,templates,noise,geometry,samples,centers,clips,features):
        import numpy as np
        m=templates.reshape(6,-1)
        evidence=clips[:,19:79].reshape(len(clips),-1)@m.T/np.sum(m*m,axis=1)
        z=np.full((len(centers),33,6),-20,'f')
        last=np.full(6,-100)
        for i,t in enumerate(centers):
            u=evidence[i].argmax()
            if evidence[i,u]>.5 and t-last[u]>=32:
                z[i,15:18,u]=15
                last[u]=t
        return z
