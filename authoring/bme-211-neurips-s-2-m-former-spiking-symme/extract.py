from pathlib import Path
import re
src = Path('upstream-repo/model_zoo/S2MFormer.py').read_text().splitlines()
def body(start,end):
    code = '\n'.join(src[start-1:end])
    code = re.sub(r'""".*?"""','',code,flags=re.S)
    code = re.sub(r'#.*','',code)
    return '\n'.join(l.rstrip() for l in code.splitlines() if l.strip())+'\n\n'
print('''"""Fixed four-step inference instrument. Channels are last only at charge sites."""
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
''')
print(body(84,98))
print('''class Pulse(nn.Module):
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
''')
print(body(162,178))
print('''class Local(nn.Module):
    def __init__(self):
        super().__init__()
        self.lif_head = Charge()
        self.expansion_factor = 3
        self.pw1 = conv(8,24,1)
        for i,k in enumerate((1,3,5),1):
            setattr(self, 'lif'+str(i), Pulse())
            setattr(self, 'dw'+str(i), conv(k=k,depth=True,gain=.42))
        self.bn1 = self.bn2 = self.bn3 = self.bn4 = nn.Identity()
''')
print(body(353,389))
print('''class Guide(nn.Module):
    def __init__(self):
        super().__init__()
        self.lif_module = Pulse()
        self.alpha = .5
        self.aggregator = lambda x: F.max_pool1d(x.flatten(0,1),3,2,1).unflatten(0,x.shape[:2])
''')
print(body(404,450))
print('''class Coactivity(nn.Module):
    def __init__(self):
        super().__init__()
        self.head, self.out = Charge(), Pulse()
        self.attn_scale = .35

    def forward(self, x):
        q = self.head(x.transpose(2,3)).unsqueeze(2)
        y = self.scaled_dot_product_attention_kv(q,q,q)
        return .6*self.out(y.squeeze(3).transpose(2,3))
''')
print(body(298,305))
print('''class DualBlock(nn.Module):
    def __init__(self):
        super().__init__()
        for prefix in ('tem','fre'):
            setattr(self,prefix+'_attn',Coactivity())
            setattr(self,prefix+'_conv',Local())
            setattr(self,prefix+'_attn_mixer',Guide())
            setattr(self,prefix+'_conv_mixer',Guide())
        self.mlp1, self.mlp2 = Gate(), Gate()
        self.mlp1_lif, self.mlp2_lif = Charge(), Charge()
''')
print(body(508,578).split('        if self.args')[0]+body(559,578).split('else:')[-1].replace('            tem_out =','        tem_out =').replace('            fre_out =','        fre_out ='))
