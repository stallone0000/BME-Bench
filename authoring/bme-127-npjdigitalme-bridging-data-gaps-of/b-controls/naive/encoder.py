from models.lstm_based import LSTMBasedModel
import torch
import torch.nn.functional as F

class ReplayEncoder(LSTMBasedModel):
    def responses(self, decoder, critic, demo, x, y, domain):
        s=x.clone().requires_grad_(True)
        fc=[]
        risk=[]
        for t in range(1,25):
            l,h=self.forward_with_hidden(demo,s[:,:t],False)
            if t<24:
                fc.append(decoder(h['embed'])-x[:,t])
            if t%12==0:
                g=torch.autograd.grad(F.binary_cross_entropy_with_logits(l[:,0],y,reduction='sum'),l,retain_graph=True)[0]
                risk.append(g*F.pad(self.predictor[:2](h['embed']),(0,1),value=1))
        a=critic.predictor[0](torch.cat((h['embed'],critic.pred_embedder(l)),1))
        loss=F.cross_entropy(critic.predictor[1:](a),domain,reduction='sum')
        dx,da=torch.autograd.grad(loss,(s,a))
        return [v.detach().numpy() for v in (torch.cat([torch.stack(fc[i:i+8]).mean(0)/3 for i in range(0,23,8)],1),torch.cat(risk,1),-dx.reshape(len(x),3,8,6).sum(2).flatten(1),da)]
