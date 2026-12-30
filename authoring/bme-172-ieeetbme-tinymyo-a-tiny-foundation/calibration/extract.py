from pathlib import Path
from sys import argv
src = Path('upstream-repo/models/TinyMyo.py').read_text().splitlines()
def lines(i,j):return '\n'.join(src[i-1:j])+'\n'
core=lines(1,16)+lines(18,26)+'''
# Modified for CPU inference. Reduced configuration, torch-native reshapes
# and MLP, no stochastic depth or downstream training dependencies.

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features, act_layer, drop):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.act = act_layer()
        self.drop = nn.Dropout(drop)
    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))

__call_trunc_normal_ = nn.init.trunc_normal_
'''+lines(33,36)+lines(38,40)+lines(48,411)+lines(554,555)+lines(579,646)
print(lines(49,52),lines(579,582),lines(646,650))
core=core[:core.index('        # reconstruction (pre-training)')]+'''
        self.model_head = PatchReconstructionHead(
            self.img_size, self.patch_size, self.in_chans, self.embed_dim)
        self.initialize_weights()

'''+lines(679,775)
core=core.replace('TinyMyo','Receiver').replace('rearrange(x, "B D C t -> B (C t) D")','x.flatten(2).transpose(1, 2)').replace('rearrange(x_patched, "B (C P) D -> B C P D", C=C, P=P)','x_patched.reshape(-1, C, P, self.embed_dim)').replace('rearrange(mask, "B C (P s) -> B C P s", s=self.patch_size)','mask.reshape(-1, C, P, self.patch_size)').replace('rearrange(x, "B C P D -> B (C P) D")','x.flatten(1, 2)')
core=core.replace('DropPath(self.drop_path) if self.drop_path > 0.0 else nn.Identity()', 'nn.Identity()')
core=core.replace('img_size: int = 1000','img_size: int = 200').replace('embed_dim: int = 192','embed_dim: int = 48').replace('n_layer: int = 8','n_layer: int = 2').replace('mlp_ratio: int = 4','mlp_ratio: int = 2').replace('= 0.1\n','= 0.0\n')
core='\n'.join(l for l in core.splitlines() if not ('task: Literal' in l or 'num_classes:' in l))+'\n'
Path(argv[1]+'/receiver.py').write_text(core)
