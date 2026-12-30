import torch

def attach(model, trace):
    def hook(name):
        def record(module,args,kwargs,out):
            x, = args or tuple(kwargs.values())
            if name=='classifier':
                out = out[1]
            if name in trace:
                raise ValueError('duplicate '+name)
            trace[name] = (x.clone(),out.clone())
        return record
    for name in 'embedding channel_embedding temporal_transformer spatial_transformer spatial_attn_pool classifier'.split():
        getattr(model,name).register_forward_hook(hook(name),with_kwargs=True)

def tensor(z):
    return torch.tensor(z,dtype=torch.float32)[None,None]

def replay(model,z):
    x = tensor(z).squeeze(1)
    t = model.temporal_transformer(model.embedding(x)+model.pos_embedding_temporal)
    s = model.spatial_transformer(model.channel_embedding(x)+model.pos_embedding_spatial)
    a = model.spatial_attn_pool(s).softmax(dim=1)
    _,o = model.classifier(torch.cat((t.mean(1),(s*a).sum(1)),1))
    return t,a[:,:,0],o
