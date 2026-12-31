import ast
from pathlib import Path
root=Path(__file__).parent/'upstream-repo'
print('from frontend import *')
for n in ast.parse((root/'wavelet_modules.py').read_text()).body:
    if isinstance(n,ast.ClassDef) and n.name=='ScaleFold':
        print(ast.unparse(n))
print("""
torch.manual_seed(42)
with torch.no_grad():
    for f,c in ((256,24),(512,32)):
        a=Mixer(f).eval()
        b=ScaleFold(mode='dynamic',num_scales=4,in_channels=c,patch_len=f//2,synthesis_kernel=3,gamma_init=a.gamma).eval()
        b.load_state_dict(dict(a.state_dict(),gamma=torch.tensor(a.gamma)))
        x=torch.randn(3,c,4*f)
        stages=pywt.swt(x.numpy(),'sym4',level=3,axis=-1,norm=True)
        spec=torch.from_numpy(np.concatenate([s[1] for s in stages[::-1]]+[stages[0][0]],axis=1))
        err=(a(x)-b(spec)).abs().max().item()
        print(f,c,err)
        assert err==0
""")
