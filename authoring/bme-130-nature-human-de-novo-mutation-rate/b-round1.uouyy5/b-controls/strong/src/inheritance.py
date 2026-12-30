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
    T,N=p.valid.shape
    state=np.arange(4)[:,None]//[2,1]%2
    diff=state[:,None]^state[None,:]
    trans=np.where(diff,p.switch[:,None,None],1-p.switch[:,None,None]).prod(-1)
    def norm(w):
        return w/w.sum(-1,keepdims=True)
    def smooth(em):
        left=np.ones_like(em)
        right=np.ones_like(em)
        for i in range(1,T):
            left[i]=norm((left[i-1]*em[i-1])@trans[i])
        for i in reversed(range(1,T)):
            right[i-1]=norm((right[i]*em[i])@trans[i].T)
        return left,right
    def mix(prob):
        return np.where(state,prob[:,None],1-prob[:,None]).prod(-1)
    rev,orient,bias=np.indices((4,4,3)).reshape(3,-1)
    prior=mix(p.flip)[:,rev]*mix(p.orient)[:,orient]*np.column_stack([p.slip/2,1-p.slip,p.slip/2])[:,bias]
    error=p.error[:,:,None,None]
    obs=p.marker[:,:,None,None]
    markers=np.where(obs<0,1,np.where(obs==(state[None,:]^state[rev,None]),1-error,error)).prod(-1)
    marker_em=(markers*mix(p.flip)[:,rev,None][:,None]).sum(2)
    left,right=smooth(marker_em)
    # Estimate the shared nuisance variables from the other siblings.
    pair=orient[:,None]^np.arange(4)
    local=evidence.sum(-1)[:,:,pair,bias[:,None]]*markers
    sibling=np.einsum('tnzs,tns->tnz',local,norm(left*right))
    weights=prior[:,None]*sibling.prod(1,keepdims=True)/sibling
    factors=np.einsum('tnz,tnzs->tns',weights,local)
    left,right=smooth(factors)
    origin=norm(left*factors*right)@state
    edge=(left*factors)[:-1,:,:,None]*trans[1:,None]*(right*factors)[1:,:,None,:]
    x=np.zeros_like(origin)
    x[1:]=np.einsum('tnij,ijs->tns',edge/edge.sum((2,3),keepdims=True),diff)
    ev=norm(np.einsum('tnzs,tnzsc->tnc',weights[...,None]*markers*(left*right)[:,:,None],evidence[:,:,pair,bias[:,None]]))
    ev[~p.valid]=np.eye(13)[0]
    return np.clip(origin,0,1),np.clip(x,0,1),ev
