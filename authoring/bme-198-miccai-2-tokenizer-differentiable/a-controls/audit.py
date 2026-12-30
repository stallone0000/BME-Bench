"""Check the public operators, independent reference and optimization objective."""
import numpy as np
import torch
from codec import reader, svr
from clinical_phantoms import build_all_scans
from reference_ops import ref_patches, track_pack, errors
from threadpoolctl import threadpool_limits

torch.manual_seed(317)
rng=np.random.default_rng(551)
gen=torch.Generator().manual_seed(992)
hu=torch.randn((13,24,20),generator=gen,dtype=torch.double)*600
sp=(2.5,220/23,260/19)
torch.testing.assert_close(reader.patches(hu,sp),ref_patches(hu,sp),atol=1e-13,rtol=0)
scans=build_all_scans()
max_pack=max_grad=max_err=max_obj=0.
with threadpool_limits(limits=1,user_api='blas'):
    for i,s in enumerate(scans):
        x,q,g = s['x'],s['questions'],s['gates']
        field=torch.randn((24,s['L']),generator=gen,dtype=torch.double)
        if i==0: field.zero_()
        m=torch.randn(42,generator=gen,dtype=torch.double)
        leaves = [a.requires_grad_() for a in [x,field,m,g]]
        public=reader.series_pack(*leaves)
        frozen=track_pack(*leaves)
        for a,b in zip(public,frozen):
            max_pack=max(max_pack,(a-b).abs().max().item())
        cot=[torch.randn(t.shape,dtype=t.dtype,generator=gen) for t in public]
        def vjp(outputs):
            return torch.autograd.grad(sum((a*b).sum() for a,b in zip(outputs,cot)),leaves)
        for a,b in zip(vjp(public),vjp(frozen)):
            max_grad=max(max_grad,(a-b).abs().max().item())
        x,field,m,g=[a.detach() for a in leaves]
        fit=svr.Fit(x.numpy().reshape(4,-1,8),q.numpy(),g.numpy())
        a=field.reshape(24,4,-1).logsumexp(1)
        idx=a.argsort(dim=1,descending=True,stable=True)[:,:2]
        prob=torch.zeros_like(a).scatter(1,idx,a.gather(1,idx).softmax(1))
        nodes=prob.numpy()@fit.x
        actual=fit.eval(nodes,m.numpy(),True)
        target=errors(x,q,g,field,m)
        max_err=max(max_err,abs(actual-target).max())
        fit.eps=0.0015
        fit.penalty=1.2
        fit.mult=rng.normal(size=7)
        fit.power=[1,2,7][i%3]
        f,df,dm=fit.eval(nodes,m.numpy())
        for _ in range(6):
            dx,dw=rng.normal(size=nodes.shape),rng.normal(size=42)
            exact=(dx*df).sum()+dw@dm
            def cost(h):
                return fit.eval(nodes+h*dx,m.numpy()+h*dw)[0]
            approx=(cost(1e-7)-cost(-1e-7))/2.e-7
            max_obj=max(max_obj,abs(approx-exact)/(1+abs(exact)))
print("pack max abs",max_pack,"VJP max abs",max_grad,"metric max abs",max_err,"72 directions max scaled gradient discrepancy",max_obj)
assert max_pack < 1.e-12 and max_grad < 1.e-11 and max_err < 1.e-12 and max_obj < 1.e-6
