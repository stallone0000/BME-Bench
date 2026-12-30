from pathlib import Path
import ast
root=Path(__file__).parent
src=root/'upstream-repo'
dst=root.parents[1]/'tasks'/root.name/'environment/models'
def extract(file, name):
    s=(src/(file+'.py')).read_text()
    fn=next(i for i in ast.walk(ast.parse(s)) if getattr(i,'name',None)==name)
    if ast.get_docstring(fn):
        fn.body.pop(0)
    return ast.unparse(fn)
dd='utils/diffusion_model/diffusion/'
s='''"""Fixed inference machinery for a single section."""
import torch
import numpy as np
from types import SimpleNamespace
from textwrap import indent

'''.replace('from textwrap import indent\n','')
from textwrap import indent
s+=extract('utils/data/load','remove_mean_with_mask')+'\n\n'
s+=extract(dd+'diffusion_utils','cosine_beta_schedule_discrete')+'\n\n'
s+='''class NoiseModel:
    def __init__(self, steps):
        self.inverse_mapping = {"p": 0}
        self.max_diffusion_steps = steps
        betas = cosine_beta_schedule_discrete(steps, [2.])
        self._betas = torch.from_numpy(betas)
        self._alphas = 1 - torch.clamp(self._betas, min=0, max=0.9999)
        log_alpha = torch.log(self._alphas)
        self._log_alpha_bar = torch.cumsum(log_alpha, dim=0)
        self._alphas_bar = torch.exp(self._log_alpha_bar)
        self._sigma2_bar = -torch.expm1(2 * self._log_alpha_bar)
        self._sigma_bar = torch.sqrt(self._sigma2_bar)
'''
for name in ['get_alpha_bar','get_sigma_bar','get_alpha_pos_ts','get_alpha_pos_ts_sq','get_sigma_pos_sq_ratio','get_positions_prefactor','sample_zs_from_zt_and_pred']:
    part=extract(dd+'noise_model',name).replace('DataHolder','SimpleNamespace')
    if name.startswith('sample_'):
        part=part.split('    sampled_pos')[0]+'''    return SimpleNamespace(positions=mu, node_mask=node_mask, t_int=s_int,
                           node_features=z_t.node_features)'''
    s+='\n'+indent(part,'    ')+'\n'
s+='\n'+extract('utils/diffusion_model/sample/sample','sample_zs_from_zt').replace('DataHolder','SimpleNamespace')+'\n\n'
s+=extract('utils/diffusion_model/sample/sample','iterate_sampling').replace('DataHolder','SimpleNamespace')+'\n'
(dst/'sampling.py').write_text(s)
