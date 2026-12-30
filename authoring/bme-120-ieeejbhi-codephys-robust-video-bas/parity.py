"""Run the original signal modules on the calibrated parameters."""
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from pulse import instrument
from spatial import WeightMapGenerator as CurrentGate

torch.manual_seed(7)
torch.set_num_threads(1)
root = Path('/source/archs')
r = (root/'code_rppgnet.py').read_text()
# Strip optional deformable branch initialization only. Its forward flag is zero.
body = r[r.index('class EmbedLayer'):r.index('class LocalStream')]
body += r[r.index('class CodeRppgNet'):r.index("if __name__")]
body = body.replace('self.rppg_local_stream = LocalStream(args)', 'pass')
body = body.replace('self.local_global_mixer = LocalGlobalMixer(args)', 'pass')
exec(body)
current = instrument()
origin = CodeRppgNet(current.args).eval()
origin.load_state_dict(current.state_dict(),strict=True)
x=torch.randn(8,300)
with torch.no_grad():
    a=origin(x)
    b=current(x)
for label,u,v in zip(['decoded waveform','query logits','commitment loss'],a,b):
    print(label,tuple(v.shape),float((u-v).abs().max()))
    assert torch.equal(u,v)
s=(root/'physnet_divided.py').read_text()
def rearrange(x,pattern):
    assert pattern=='b c t h w -> b (c t) h w'
    return x.reshape(x.shape[0],-1,8,8)
exec(s[s.index('class WeightMapGenerator'):])
orig=WeightMapGenerator().eval()
gate=CurrentGate().eval()
orig.load_state_dict(gate.state_dict(),strict=True)
x=torch.randn(8,2,5,8,8)
with torch.no_grad():
    assert torch.equal(orig(x),gate(x))
print("spatial gate",tuple(gate(x).shape),0.)
