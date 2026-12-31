import torch
class Guidance:
    def __init__(self,detector,angles,blank,counts,scatter):
        self.valid = counts >= 0
        self.paths = -torch.log((counts / blank - scatter).clamp_min(1e-4)) / .183
        self.a = detector.matrix
        self.inv = (self.a.T @ torch.linalg.inv(self.a@self.a.T + 1.2*torch.eye(len(self.a))))
    def offsets(self,i,clean):
        return torch.zeros(self.paths.shape[:2])
    def correct(self,i,clean,offsets,residual,gradient):
        return (clean-(self.inv@residual.transpose(1,2).reshape(-1,24)).T.reshape(clean.shape)).clip(0,2)
