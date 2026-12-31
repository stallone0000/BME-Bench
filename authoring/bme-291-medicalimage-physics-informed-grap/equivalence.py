"""CPU parity for the source functions using the identical directed edge list."""
import ast, sys
from types import SimpleNamespace
import numpy as np
import torch
sys.path[:0] = ['/workspace','/tests']
from run_verifier import generate_case, REGIMES
import main

def scatter(x,index,dim,reduce):
    assert dim==0 and reduce=='mean'
    vals = torch.zeros((int(index.max())+1,*x.shape[1:]),dtype=x.dtype)
    return vals.index_add_(dim,index,x)/torch.bincount(index).view(-1,1,1)

env = dict(torch=torch, scatter=scatter, rho=1060,mu=.004,
           tets_to_edge_index=lambda t:t)
for path in ['/source/transforms/fem.py','/source/main.py']:
    tree = ast.parse(open(path).read())
    for node in tree.body:
        if isinstance(node,ast.FunctionDef) and node.name in {
            'compute_jacobian','compute_laplacian','compute_wss','project_onto_plane',
            'compute_continuity_residual','compute_momentum_residual'}:
            exec(compile(ast.Module([node],type_ignores=[]),path,'exec'),env)

err=np.zeros(3)
for i,cfg in enumerate(REGIMES.values()):
    payload,field=generate_case(np.random.default_rng(99022+i),cfg)
    d=SimpleNamespace(**payload)
    assert np.max(np.linalg.norm(field,axis=1)) < 2.5
    t=SimpleNamespace(pos=torch.from_numpy(d.pos.copy()),tets=torch.from_numpy(d.edge_index.copy()))
    f=torch.from_numpy(field)
    J=env['compute_jacobian'](t.pos,t.tets,f)
    result=(env['compute_continuity_residual'](J),
        env['compute_momentum_residual'](t,J,f),
        env['compute_wss'](J[d.wall.copy()],torch.from_numpy(d.normal[d.wall])))
    for n,(a,b) in enumerate(zip(main.diagnostics(d,field),result)):
        np.testing.assert_allclose(a,b.numpy(),atol=1e-8,rtol=1e-9)
        err[n]=max(err[n],abs(a-b.numpy()).max())
print('6 cases, max absolute C M T errors',err)
