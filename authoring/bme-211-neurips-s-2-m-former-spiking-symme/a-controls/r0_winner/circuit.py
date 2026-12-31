"""Fixed four-step inference instrument. Channels are last only at charge sites."""
import torch
from torch import nn
from torch.nn import functional as F


class Charge(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.linspace(-.18, .18, 8)
        self.bias = torch.linspace(.02, .065, 8)
        self.v_reset = 0.
        self.decay_input = True

    def forward(self, sequence):
        self.v = torch.zeros_like(sequence[:1])
        events = []
        for current in sequence.split(1):
            self.neuronal_charge(current)
            fired = (self.v >= 1).float()
            self.v = self.v * (1-fired)
            events.append(fired)
        return torch.cat(events)

    def neuronal_charge(self, x: torch.Tensor):
        w_softmax = F.softmax(self.w, dim=0).view(1, 1, 1, -1)
        if self.decay_input:
            if self.v_reset is None or self.v_reset == 0.:
                self.v = self.v + (x - self.v) * w_softmax + self.bias.view(1, 1, 1, -1)
            else:
                self.v = self.v + (x - (self.v - self.v_reset)) * w_softmax + self.bias.view(1, 1, 1, -1)
        else:
            if self.v_reset is None or self.v_reset == 0.:
                self.v = self.v * (1. - w_softmax) + x +self.bias.view(1, 1, 1, -1)
            else:
                self.v = self.v - (self.v - self.v_reset) * w_softmax + x + self.bias.view(1, 1, 1, -1)


class Pulse(nn.Module):
    def forward(self, sequence):
        v = 0
        events = []
        for current in sequence:
            v = .5*v + current
            spike = (v >= 1).float()
            v = v*(1-spike)
            events.append(spike)
        self.events = torch.stack(events)
        return self.events


class Filter(nn.Conv1d):
    def forward(self, x):
        return super().forward(x.flatten(0,1)).unflatten(0,x.shape[:2])


def conv(i=8, o=8, k=3, depth=False, gain=1.):
    layer = Filter(i,o,k,padding=k//2,groups=i if depth else 1,bias=False)
    with torch.no_grad():
        layer.weight.zero_()
        for j in range(o):
            layer.weight[j,0 if depth else j%i,k//2] = gain
            if not depth:
                layer.weight[j,(j+1+j//i)%i,k//2] = .35*gain
            if k>1:
                layer.weight[j,:,k//2-1] = layer.weight[j,:,k//2]*.25
                layer.weight[j,:,k//2+1] = layer.weight[j,:,k//2]*.25
    return layer


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.lif1 = Charge()
        for i in range(2,8):
            setattr(self, 'lif'+str(i), Pulse())
        self.fc1 = conv(8,16,1)
        self.head_conv = conv(16,16)
        self.dw, self.dw2 = conv(depth=True), conv(depth=True)
        self.last_conv = conv(gain=.65)
        self.fc2 = conv(k=1,gain=4.)
        self.head_conv_bn = self.dw_bn = self.dw2_bn = self.last_conv_bn = nn.Identity()

    def forward(self, inputs):
        inputs_spike = self.lif1(inputs.permute(0,1,3,2)).permute(0,1,3,2)
        x = self.fc1(inputs_spike)
        x = self.head_conv_bn(self.head_conv(self.lif2(x)))
        x_in, v = x.chunk(2, dim=-2)
        x = self.dw_bn(self.dw(self.lif3(x_in)))
        v = self.dw2_bn(self.dw2(self.lif4(v)))
        x = self.lif5(x)
        v = self.lif6(v)
        x = torch.sum(x, dim=2, keepdim=True)
        v = torch.mul(v, x)
        v = self.lif7(self.last_conv_bn(self.last_conv(v)))
        v = self.fc2(v)
        return v


class Local(nn.Module):
    def __init__(self):
        super().__init__()
        self.lif_head = Charge()
        self.expansion_factor = 3
        self.pw1 = conv(8,24,1)
        for i,k in enumerate((1,3,5),1):
            setattr(self, 'lif'+str(i), Pulse())
            setattr(self, 'dw'+str(i), conv(k=k,depth=True,gain=.42))
        self.bn1 = self.bn2 = self.bn3 = self.bn4 = nn.Identity()

    def channel_shuffle(self, x, groups):
        time_steps, batchsize, num_channels, tokens = x.data.size()
        channels_per_group = num_channels // groups
        x = x.view(time_steps, batchsize, groups,
                   channels_per_group, tokens)
        x = torch.transpose(x, 2, 3).contiguous()
        x = x.view(time_steps, batchsize, -1, tokens)
        return x
    def forward(self, inputs):
        x = inputs
        x = self.lif_head(x.permute(0, 1, 3, 2)).permute(0, 1, 3, 2)
        x = self.pw1(x)
        x = self.bn1(x)
        x1, x2, x3 = torch.split(x, x.size(2) // self.expansion_factor, dim=2)
        x1 = self.lif1(x1)
        x1 = self.dw1(x1)
        x1 = self.bn2(x1)
        x2 = self.lif2(x2)
        x2 = self.dw2(x2)
        x2 = self.bn3(x2)
        x3 = self.lif3(x3)
        x3 = self.dw3(x3)
        x3 = self.bn4(x3)
        out = x1 + x2 + x3
        out = self.channel_shuffle(out, 2)
        return out


class Guide(nn.Module):
    def __init__(self):
        super().__init__()
        self.lif_module = Pulse()
        self.alpha = .5
        self.aggregator = lambda x: F.max_pool1d(x.flatten(0,1),3,2,1).unflatten(0,x.shape[:2])

    def forward(
            self,
            x: torch.Tensor,
            global_fusion: torch.Tensor,
            base_x: torch.Tensor,
            total_tokens: int
    ) -> torch.Tensor:
        x_lif = self.lif_module(x)
        fuse_len = int(total_tokens * self.alpha)
        refine_len = int(total_tokens - fuse_len)
        fusion_part = global_fusion.unsqueeze(-1).repeat(1, 1, 1, fuse_len)
        refine_part = x_lif.mean(-1, keepdim=True).repeat(1, 1, 1, refine_len)
        fusion_tokens = torch.cat([fusion_part, refine_part], dim=-1)
        out = x_lif * fusion_tokens
        out = out + x
        out = torch.cat((out, self.aggregator(base_x)), dim=-1)
        return out


class Coactivity(nn.Module):
    def __init__(self):
        super().__init__()
        self.head, self.out = Charge(), Pulse()
        self.attn_scale = .35

    def forward(self, x):
        q = self.head(x.transpose(2,3)).unsqueeze(2)
        y = self.scaled_dot_product_attention_kv(q,q,q)
        return .6*self.out(y.squeeze(3).transpose(2,3))

    def scaled_dot_product_attention_kv(self, q, k, v):
        attn = (k.transpose(-2, -1) @ v) * self.attn_scale
        x = q @ attn
        x = x.transpose(2, 3)
        return x


class DualBlock(nn.Module):
    def __init__(self):
        super().__init__()
        for prefix in ('tem','fre'):
            setattr(self,prefix+'_attn',Coactivity())
            setattr(self,prefix+'_conv',Local())
            setattr(self,prefix+'_attn_mixer',Guide())
            setattr(self,prefix+'_conv_mixer',Guide())
        self.mlp1, self.mlp2 = Gate(), Gate()
        self.mlp1_lif, self.mlp2_lif = Charge(), Charge()

    def forward(self, tem, fre):
        T, B, tem_D, tem_tokens = tem.shape
        T, B, fre_D, fre_tokens = fre.shape
        tem_attn = self.tem_attn(tem) + tem
        fre_attn = self.fre_attn(fre) + fre
        fusion = torch.cat((tem_attn, fre_attn), dim=-1)
        fusion = self.mlp1(fusion)
        fusion = self.mlp1_lif(fusion.permute(0,1,3,2)).permute(0,1,3,2).mean(-1)
        tem_out = self.tem_attn_mixer(
            x=tem_attn,
            global_fusion=fusion,
            base_x=tem_attn,
            total_tokens=tem_tokens
        )
        fre_out = self.fre_attn_mixer(
            x=fre_attn,
            global_fusion=fusion,
            base_x=fre_attn,
            total_tokens=fre_tokens
        )
        tem_conv = self.tem_conv(tem_out) + tem_out
        fre_conv = self.fre_conv(fre_out) + fre_out
        fusion1 = torch.cat((tem_conv, fre_conv), dim=-1)
        fusion1 = self.mlp2(fusion1)
        fusion1 = self.mlp2_lif(fusion1.permute(0,1,3,2)).permute(0,1,3,2).mean(-1)

        tem_out = self.tem_conv_mixer(
                x=tem_conv,
                global_fusion=fusion1,
                base_x=tem_conv,
                total_tokens=tem_tokens * 1.5
            )
        fre_out = self.fre_conv_mixer(
                x=fre_conv,
                global_fusion=fusion1,
                base_x=fre_conv,
                total_tokens=fre_tokens * 1.5
            )
        return tem_out, fre_out


    def observe(self, paths, montage):
        """Return the tap arrays in path, window order."""
        w = paths.unfold(1,128,64).flatten(0,1)
        spectrum = torch.fft.rfft(montage @ w).abs().square() / (128**2/2)
        edges = [1,4,8,13,30,46]
        power = torch.stack([spectrum[...,i:j].sum(-1) for i,j in zip(edges,edges[1:])],-1)
        entropy = .5*torch.log(2*torch.pi*torch.e*(power+.01))
        # Each spectral site contributes a pair of opposite polarities.
        f = torch.cat((entropy, 2.-entropy),-1)
        s = 1.5 + 1.35*w
        tem, fre = self(s.repeat(4,1,1,1), (2*f).repeat(4,1,1,1))
        spikes = self.tem_attn_mixer.lif_module.events.transpose(0,1)
        fused = torch.cat((tem,fre,fre[..., -1:]),-1)
        pooled = fused.reshape(4,len(w),8,-1,3).mean(-1).transpose(0,1)
        return entropy, spikes, pooled

    # Editable receiver starts here
    def restore(self, record):
        """Return the source estimate, contact probabilities and uncertainty state."""
        from receiver import restore
        return restore(record)

    def propagate(self, record, mean, state):
        """Return eight possible source histories with the specified centre."""
        from receiver import propagate
        return propagate(record, mean, state)
