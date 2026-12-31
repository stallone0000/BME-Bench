"""Independent packet-to-drive alternative exposed outside the registered pipeline."""
import numpy as np


class Decoder:
    @staticmethod
    def features(packet):
        x = np.frombuffer(packet,'>i2').reshape(-1,38)[:,:32].astype(float)
        return np.std(np.diff(x,axis=0),axis=0)

    def __init__(self,packets,targets):
        x = np.array([self.features(p) for p in packets])
        self.rest = x[targets.max(1)==0].mean(0)
        self.model = np.linalg.lstsq(x-self.rest,targets,rcond=.001)[0]
        self.prev = np.zeros(4)

    def step(self,packet):
        drive = np.clip((self.features(packet)-self.rest)@self.model,0,1)
        drive *= min(1,2.6/max(drive.sum(),1e-9))
        delta = drive-self.prev
        self.prev += delta*min(.4,.2/max(abs(delta).max(),1e-9))
        return self.prev.copy()
