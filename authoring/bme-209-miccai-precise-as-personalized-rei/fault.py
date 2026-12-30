import numpy as np
import torch
from profiles import scenario
from verify import build_history_tree, evaluate_policy
from dynamics import reference, dispatch_error, release_guard, excess
from afa.reader import load_reader
from afa.study import Reader
from afa.exam import Exam
torch.set_num_threads(2)
reader = load_reader(Reader)
tree = build_history_tree()
# Positive only between two adjacent quadrature nodes. Catching this
# needs a true interval check even with exact integration at the nodes.
nodes,_ = np.polynomial.legendre.leggauss(10)
q = .16 + .002*(.01-nodes**2)
assert q.max()<.16
law = np.stack([.8-q,np.full_like(q,.2),q],1)[:,None,None,:]
safe,ends = release_guard(np.repeat(law,3,axis=2),np.array([1]),nodes)
assert ends[0] and not safe[0]
print("interior maximum strictly between quadrature nodes rejected")
for seed in (620729,1964792474):
    max_joint = 0
    depths = []
    for i in range(12):
        x = scenario(i,seed)
        for k in ('emit','move','slip_emit','slip_move'):
            assert x[k].min()>0
            np.testing.assert_allclose(x[k].sum(-1),1,atol=1.e-14,rtol=0)
        for k in ('energy','seconds'):
            assert (np.ptp(x[k][...,:3],axis=-1)==0).all()
        l = reader.predict(x['bank'])
        exam = Exam(x,l)
        j = exam.joint()
        ref,t,legal,grades,groups,blocked,aux = reference(tree,x,l)
        max_joint = max(max_joint,np.abs(j-ref).max())
        np.testing.assert_allclose(j,ref,atol=1.e-14,rtol=1.e-12)
        np.testing.assert_array_equal(np.concatenate([p[2] for p in exam.paths]),legal[:,0])
        np.testing.assert_array_equal(np.concatenate([p[3] for p in exam.paths]),t)
        for d,(parent,slot,allow) in enumerate(exam.edges):
            rows = tree['layer_starts'][d]+parent
            edge = groups[rows]*4+slot
            common = np.ones(edge.max()+1,bool)
            common[edge[~allow]] = False
            np.testing.assert_array_equal(legal[rows,slot+1],common[edge])

            child = tree['children'][rows,slot]
            np.testing.assert_allclose(ref[child].sum((1,4)),ref[rows].sum(3),atol=1e-15,rtol=1e-12)
        ids = np.concatenate([g+i*20000 for i,g in enumerate(exam.groups)])
        assert len(np.unique(groups))==len(np.unique(ids))==len(np.unique(np.stack([groups,ids],1),axis=0))
        # Independently evaluate the elevated charge polynomials at
        # the quadrature nodes, before any decision weighting.
        from math import comb
        z = .5*(aux[0]+1)
        transform = np.array([comb(9,k)*z**k*(1-z)**(9-k) for k in range(10)])
        paid = np.concatenate(exam.charge) @ transform
        np.testing.assert_allclose(paid,aux[2][:,1:].transpose(1,2,0),atol=1e-14,rtol=1e-12)
        pol = exam.policy(j)
        assert dispatch_error(pol,groups)<=1e-12
        assert not any(c['violations'] for c in excess(tree,x,pol,groups,aux))
        if i == 0:
            # Arrange an immediate referral on every possible on-policy
            # history. On off-policy branches continue while physically legal.
            stray = np.zeros_like(pol)
            choices = np.where(legal[:,1:5].any(1),legal[:,1:5].argmax(1)+1,5)
            choices[tree['depth']==1] = 5
            stray[np.arange(len(pol)),choices] = 1
            assert not stray[~legal].any() and dispatch_error(stray,groups)==0.
            errors = excess(tree,x,stray,groups,aux)
            assert errors[-1]['violations']==0 and any(c['violations'] for c in errors[:-1])
            print(seed,"off-path exposure detection",errors,flush=True)

        shadow = np.zeros_like(pol)
        shadow[:,5] = 1
        shadow[0] = np.eye(6)[1]
        assert evaluate_policy(tree,x,ref,t,grades,shadow) is None
        # Independent flow check for terminal grade mass and losses.
        reach = np.ones(len(pol))
        for d,(parent,slot,_) in enumerate(exam.edges):
            rows = tree['layer_starts'][d]+parent
            reach[tree['children'][rows,slot]] = (reach[rows]*pol[rows,slot+1])[:,None]
        stop = reach*(pol[:,0]+pol[:,5])
        np.testing.assert_allclose(np.einsum('i,igyw->gy',stop,j),x['prior'].sum(2),atol=1e-13,rtol=0)
        depths.append(np.bincount(tree['depth'],weights=stop*j.sum((2,3)).mean(1)))
        a,r,_ = exam.losses(j)
        coeff = (reach[:,None]*(pol[:,0,None]*a+pol[:,5,None]*r)).sum(0)
        expected = (coeff[:12]/coeff[12:]).reshape(3,4)
        _,actual,_ = evaluate_policy(tree,x,ref,t,grades,pol)
        np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-14)
    print(seed,"maximum joint error",max_joint,"average stop fractions",np.mean(depths,0),"max 4th",np.max(depths,0)[4],flush=True)
