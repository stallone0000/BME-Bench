import torch
from torch.nn import functional as F
from models.lstm_based import LSTMBasedModel


class ReplayEncoder(LSTMBasedModel):
    def responses(self, decoder, critic, demo, x, y, domain):
        # Three piecewise constant calibration offsets for each stay.
        delta = torch.zeros(len(x),3,6,dtype=x.dtype,requires_grad=True)
        signal = x + delta.repeat_interleave(8,1)
        logits, hidden = self.forward_with_hidden(demo,signal,False)
        outcome = []
        for end in (12,24):
            h = self._embed(demo,x[:,:end]).detach()
            state = self.predictor[:2](h)
            prob = self.predictor[2](state).sigmoid()
            outcome.append((prob-y[:,None])*F.pad(state,(0,1),value=1))
        z = hidden['embed']
        joint = torch.cat((z,critic.pred_embedder(logits)),1)
        pre = critic.predictor[0](joint)
        score = critic.predictor[2](critic.predictor[1](pre))
        loss = F.cross_entropy(score,domain,reduction='sum')
        sensitivity, pressure = torch.autograd.grad(loss,(delta,pre))

        with torch.no_grad():
            states = self.ts_encoder(x[:,:-1])[0]
            context = self.demo_encoder(demo)[:,None,:].expand(-1,23,-1)
            estimate = decoder(torch.cat([context,self.leaky_relu(states)],2))
            error = estimate-x[:,1:]
            rec = torch.cat([error[:,i:i+8].mean(1)/3 for i in (0,8,16)],1)
        return tuple(a.detach().numpy() for a in
                     (rec,torch.cat(outcome,1),-sensitivity.flatten(1),pressure))
