import torch
from torch import nn
import numpy as np
from guidance_extrapolation import drift, SIZE
from direction_map import DIRECTION_VECTORS


class Navigator(nn.Module):
    def encode_observation(self, images, coords, obs_mask):
        if hasattr(self, "last"):
            del self.last
        # Encode the observed tissue reference frame in pixels per frame.
        motion = []
        for i,n in enumerate(obs_mask.sum(1).tolist()):
            xy = np.rint(coords[i,:n].numpy()*SIZE)
            motion.append(drift(images[i,:n].numpy(),xy))
        return torch.from_numpy(np.stack(motion))

    def condition_on_probe(self, z_ctx, probe, displacement):
        return z_ctx, probe, displacement

    def condition_on_wrist(self,z_ctx,sweeps,encoder):
        return {"static":z_ctx,"cal":(sweeps,encoder)}

    def observe_load(self,z_ctx,sample,active):
        k = z_ctx["clock"]
        free = (k>=z_ctx["start"]) & active.numpy()
        flex = z_ctx["wrist"].update(sample,free)
        corrections = []
        for (angles,A,r), (arc,u,v) in zip(z_ctx["pose"],flex):
            theta = angles[min(k,len(angles)-1)]
            end = theta + arc/r
            corrections.append(np.array([u+r*(np.cos(end)-np.cos(theta)),
                                         v+r*(np.sin(end)-np.sin(theta))]) @ A)
        z_ctx["correction"] = torch.Tensor(np.array(corrections))
        z_ctx["clock"] += 1
        return z_ctx

    def predict_step(self, z_ctx, current_pos, guidance_pos, step_ratio):
        k = (step_ratio[:,0]*z_ctx["horizon"]).round().long()
        delta = z_ctx["plan"][torch.arange(len(k)),k]-current_pos
        scale = torch.tensor([1263.,901.])
        target = delta*scale + z_ctx["correction"]
        target *= (10/target.norm(dim=1,keepdim=True).clamp_min(10))
        if hasattr(self, 'last'):
            change = target-self.last
            target = self.last+change*(6/change.norm(dim=1,keepdim=True).clamp_min(6))
        delta = target/scale
        norm = delta.norm(dim=1, keepdim=True)
        # Adjacent compass bins. Relate directional uncertainty to travel
        # and horizon. Allow modest steering error in exchange for calibration.
        phi = torch.atan2(delta[:,0:1],-delta[:,1:2]) * (4/torch.pi)
        d = ((phi-torch.arange(8)+4)%8-4).abs()
        width = ((.00032+.00023*step_ratio)/(norm+.00001)).clamp(.13,.85)
        p = torch.special.ndtr((.5-d)/width)-torch.special.ndtr((-.5-d)/width)
        p = .19*p+.81*(1-d).relu()
        logits = torch.cat([p, torch.zeros_like(norm)],1).clamp_min(1e-8).log()
        v = logits.softmax(1) @ DIRECTION_VECTORS
        mag = (delta*v).sum(1,keepdim=True)/v.square().sum(1,keepdim=True).clamp_min(.2)
        mag = mag.clamp(0,.05)
        self.last = v*mag*scale
        return logits,mag
