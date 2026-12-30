import torch
import torch.nn.functional as F
from models.lstm_based import LSTMBasedModel

class ReplayEncoder(LSTMBasedModel):
    def responses(self, decoder, critic, demo, x, y, domain):
        X=x.detach().requires_grad_()
        Z=self.leaky_relu(self.ts_encoder(X)[0])
        z=torch.cat([self.demo_encoder(demo)[:,None].expand_as(Z),Z],2)
        err=decoder(z[:,:23])-X[:,1:]
        forecast=torch.cat([v.mean(1)/3 for v in err.split([8,8,7],1)],1)
        h=self.predictor[:2](z[:,[11,23]])
        logit=self.predictor[2](h)
        mortality=F.pad(h,(0,1),value=1)*(logit.sigmoid()-y[:,None,None])
        a=critic.predictor[0](torch.cat([z[:,-1],critic.pred_embedder(logit[:,1])],1))
        loss=F.cross_entropy(critic.predictor[1:](a),domain,reduction='sum')
        dx,bias=torch.autograd.grad(loss,(X,a))
        return tuple(v.detach().numpy() for v in (forecast,mortality.flatten(1),-dx.reshape(len(y),3,8,6).sum(2).flatten(1),bias))
