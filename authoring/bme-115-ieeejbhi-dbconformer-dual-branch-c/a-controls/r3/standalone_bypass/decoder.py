import torch
class Monitor(torch.nn.Module):
    def load_calibration(self,path):
        return self.eval()

    def forward(self,x):
        t = x.reshape(1,20,8,128).mean(-1).transpose(1,2)
        return t.repeat(1,1,2),x[:,0].square().mean(-1).softmax(1),t.mean(1)[:,:2]
