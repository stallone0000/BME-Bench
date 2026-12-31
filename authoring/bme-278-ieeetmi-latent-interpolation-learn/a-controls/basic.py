import torch

def condition(a,b,level):
    pair = torch.cat([a,b],1).transpose(1,2).flatten(0,1).contiguous()
    return pair, torch.zeros(len(pair),3,32,32)
