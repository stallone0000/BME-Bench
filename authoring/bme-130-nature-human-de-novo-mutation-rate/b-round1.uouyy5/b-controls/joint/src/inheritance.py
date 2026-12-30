import itertools
import numpy as np

def convert_state(state, haplotype, all_states):
    if haplotype in ["B", "D", "hap2", "hap4"]:
        common_state = set(all_states) ^ set(state)
    else:
        common_state = state
    return common_state


def create_transition_matrix(states, stay_same_likelihood, change_punishment):
    num_states = len(states)
    transition_matrix = np.zeros([num_states, num_states])

    for i in range(num_states):
        for j in range(num_states):

            dissimilarity = len(set(states[i]) ^ set(states[j]))

            if dissimilarity == 0:
                likelihood = stay_same_likelihood
            else:
                likelihood = (stay_same_likelihood - change_punishment) ** dissimilarity

            transition_matrix[i][j] = likelihood

    return transition_matrix


def powerset(iterable):
    "powerset([1,2,3]) --> () (1,) (2,) (3,) (1,2) (1,3) (2,3) (1,2,3)"
    s = list(iterable)
    return itertools.chain.from_iterable(
        itertools.combinations(s, r) for r in range(len(s) + 1)
    )


def marker_table(raw):
    """Encode sibling subsets and canonical A or C carriage."""
    T, N, _ = raw.alt.shape
    children = tuple(range(N))
    states = list(powerset(children))
    bits = np.array([[int(c in s) for c in children] for s in states])
    changes = -np.log2(create_transition_matrix(states, 1., .5)).astype(int)
    calls = raw.alt.copy()
    for t in range(T):
        for side in range(2):
            phase = "ABCD"[2*side + raw.phase[t, side]]
            present = np.flatnonzero(raw.alt[t,:,side] == 1)
            first = convert_state(present, phase, children)
            for c in children:
                if calls[t,c,side] >= 0:
                    calls[t,c,side] = int(c in first)
    return bits, changes, calls


# EDIT BELOW
def infer(p,evidence):
    t,n=p.valid.shape
    bits,chg,marker=(p.bits,p.changes,p.marker)
    k=len(bits)
    obs=[]
    for i in range(2):
        a=marker[:,:,i,None]
        e=p.error[:,:,i,None]
        f=p.flip[:,i,None]
        obs.append(sum(weight*np.where(a<0,1,np.where(a==(bits.T^rev),1-e,e)).prod(1) for rev,weight in enumerate([1-f,f])))
    markers=obs[0][:,:,None]*obs[1][:,None,:]
    trans=p.switch[...,None,None]**chg*(1-p.switch[...,None,None])**(n-chg)
    lik=evidence
    lab=(2*bits[:,None]+bits[None,:]).transpose(2,0,1)
    orient=np.arange(4)[:,None]//[2,1]%2
    prior=np.where(orient,p.orient[:,None],1-p.orient[:,None]).prod(-1)
    bias=np.column_stack([p.slip/2,1-p.slip,p.slip/2])
    mass=lik.sum(-1)
    def joint(i):
        A=prior[i,:,None,None,None]*bias[i,None,:,None,None]
        for j in range(n):
            A=A*mass[i,j].T[:,lab[j]^np.arange(4)[:,None,None]].transpose(1,0,2,3)
        return A
    hist=[]
    post=np.ones((k,k))
    for i in range(t):
        l,r=trans[i]
        pre=l@post@r*markers[i]
        em=joint(i).sum((0,1))
        hist.append((pre,em,post))
        post=pre*em
        post/=post.sum()
    u=np.zeros((t,n,2)); x=u.copy(); ev=np.zeros((t,n,13))
    back=np.ones_like(post)
    for i in reversed(range(t)):
        pre,em,prev=hist[i]
        A=joint(i)*pre*back
        A/=A.sum()
        marg=A.sum((0,1))
        u[i]=np.stack([marg.sum(1)@bits,marg.sum(0)@bits],1)
        for j in range(n):
            mix=np.stack([A[:,:,lab[j]==b].sum(-1) for b in range(4)])
            prob=sum(mix[np.arange(4)^b,b] for b in range(4))
            ev[i,j]=np.einsum('ab,abc->c',prob/mass[i,j],lik[i,j])
        l,r=trans[i]
        g=back*em*markers[i]
        for s,M in enumerate([l*(prev@r@g.T),r*(prev.T@l@g)]):
            x[i,:,s]=np.einsum('ij,ijc->c',M/M.sum(),bits[:,None]^bits[None,:])
        back=l@g@r
        back/=back.sum()
    ev[~p.valid]=np.eye(13)[0]
    return tuple(np.clip(v,0,1) for v in (u,x,ev))
