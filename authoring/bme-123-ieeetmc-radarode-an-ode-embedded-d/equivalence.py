from pathlib import Path
import torch
from nets import ODE_solver as cleaned

# Execute the unmodified upstream numerical function bodies with training,
# demo, and project-level import dependencies omitted.
root=Path('/up')
ode=(root/'utils/ODE/ode_params.py').read_text()
eq=(root/'utils/ODE/equations.py').read_text()
solver=(root/'nets/ODE_solver.py').read_text()
env={}
exec('import math, torch, logging\n'+ode[ode.index('class ODEParams'):]+
     '\n'+eq[eq.index('def d_x_d_t'):eq.index('# for test only')]+
     '\n'+solver[solver.index('default_input ='):solver.index('class conv2DBlock')],env)
torch.manual_seed(77)
x=torch.rand(81,15)*.6-.3
original=env['ode1_solver'](env['scale_output'](x))
actual=cleaned.ode1_solver(cleaned.scale_output(x))
print('traj shape',tuple(actual.shape),'max abs diff',(actual-original).abs().max().item(),
      'bitwise_equal',torch.equal(original,actual))
assert torch.equal(original,actual)
