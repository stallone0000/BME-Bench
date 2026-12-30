"""The fixture side uses the pristine banks and an independent index implementation."""
import importlib.util
import torch

spec = importlib.util.spec_from_file_location("factory", "/opt/factory.py")
factory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(factory)


class Reference:
    def __init__(self):
        self.net = factory.calibrated()
        self.order = factory.ORDER

    def __call__(self,x,mask=None):
        net = self.net
        if mask is not None:
            x=x.masked_fill(mask[...,None],0)
        b,c,n,d=x.shape
        a=net.patch_embedding(x[:,self.order])
        for block in net.encoder.layers:
            u=a.permute(0,1,3,2).contiguous().view(b*c,d,n,1)
            conv=torch.cat([f(u) for f in net.TemEmbedEEGLayer.convs],1)
            a=a+conv.reshape(b,c,d,n).permute(0,1,3,2)
            a=a+net.BrainEmbedEEGLayer(a,net.area_config)
            u=block.norm1(a).flatten(0,1)
            w=torch.empty_like(u)
            for k in range(min(n,5)):
                v=u[:,k::5]
                w[:,k::5]=block.inter_window_attn(v,v,v,need_weights=False)[0]
            a=a+w.reshape_as(a)
            a=a+block._inter_region_attention_static(block.norm2(a))
            a=a+block._ff_block(block.norm3(a))
        return net.proj_out(a)[:,[self.order.index(i) for i in range(c)]]
