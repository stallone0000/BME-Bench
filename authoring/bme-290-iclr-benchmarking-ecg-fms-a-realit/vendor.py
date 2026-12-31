from pathlib import Path
import ast
src=Path(__file__).parent/'upstream-repo/code/clinical_ts'
out=Path('clinical_ts')
def read(f):
    return (src/(f+'.py')).read_text()
def save(f,s):
    (out/(f+'.py')).write_text(ast.unparse(ast.parse(s))+'\n')
def cut(s,a,b,rep=''):
    i=s.index(a)
    return s[:i]+rep+s[s.index(b,i):]
s=read('models/s42')
s=cut(s,'from pytorch_lightning','_c2r =','from einops import rearrange, repeat\ncontract=torch.einsum\nlog=logging.getLogger(__name__)\n')
s=cut(s,'def cauchy_conj','def Activation','''def cauchy_conj(v,z,w):
    # Exact small-state CPU backend with both conjugate halves
    return (_conj(v)[...,None]/(z-_conj(w)[...,None])).sum(-2)

''')
s=cut(s,'        if has_cauchy_extension','        r = r * dt','        r = cauchy_conj(v, z, w)\n')
s=cut(s,'    def _step_state(self','    def register(')
s=cut(s,'    def step(self, u, state, **kwargs):','class S4(')
s=s[:s.index('    def step(self, u, state):')]
s=cut(s,'        if verbose:\n            import src','        self.h = d_model')
save('models/s42',s)
save('models/s4_model',read('models/s4_model'))
s=read('utils/heads')
s=cut(s,'    \'\'\'V-JEPA','    def __init__')
save('utils/heads',s)
s=read('data/time_series_dataset_transforms')
s='import numpy as np\n'+s[s.index('class Compose'):s.index('class RandomCrop')]+s[s.index('class FixedCrop'):s.index('class GaussianNoise')]+s[s.index('class Transform('):s.index('class StaticTransform')]
save('data/time_series_dataset_transforms',s.replace('self.end_idx<len','self.end_idx<=len'))
s=read('data/time_series_dataset')
s=s[s.index('    def aggregate_predictions',s.index('class TimeSeriesDataset(')):]
save('data/time_series_dataset','import numpy as np\nclass TimeSeriesDataset:\n'+s[:s.index('@dataclass')])
