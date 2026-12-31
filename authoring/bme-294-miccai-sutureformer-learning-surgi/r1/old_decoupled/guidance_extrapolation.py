import torch

def generate_test_guidance(obs_coords,obs_mask,n_pred,images,demos,context):
    h = int(n_pred.max())
    pred = torch.zeros(len(n_pred),h,2)
    for i,n in enumerate(obs_mask.sum(1).tolist()):
        recent = obs_coords[i,max(0,n-5):n]
        t = torch.arange(len(recent)).float()
        v = ((t-t.mean())@recent)/(t-t.mean()).square().sum()
        pred[i] = recent[-1]+torch.arange(1,h+1)[:,None]*v
    return pred.clamp(0,1)
