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
    like,left=evidence
    t,n=p.valid.shape
    k=2**n
    masks=(np.arange(k)[:,None]>>np.arange(n))&1
    xor=np.arange(k)[:,None]^np.arange(k)
    o=np.empty((t,n,2))
    local=np.empty_like(o)
    d=np.zeros_like(o)
    for s in range(2):
        # Compute the marginal tract boundary hazard on this side.
        boundary=np.zeros(t)
        idle=1.
        new=active=0.
        for i,j in enumerate(p.focus):
            if j<0:
                boundary[i]=new+active
                idle,new,active=1.,0.,0.
            else:
                begin=idle*p.start[i]*(p.paternal[i] if s==0 else 1-p.paternal[i])
                boundary[i]=begin+active*(1-p.extend[i])
                new,active=begin,new+active*p.extend[i]
                idle*=1-p.start[i]
        sw=p.switch[:,s,None,None]
        prob=np.where(masks,sw,1-sw).prod(-1)
        for j in range(n):
            alt=masks[:,j]^masks[:,p.peer[:,j,s]].T
            observed=p.contrast[:,j,s,None]
            prob*=np.where(observed<0,1,np.where(observed==alt,.976,.024))
        focus=np.maximum(p.focus,np.r_[-1,p.focus[:-1]]).clip(0)
        alt=prob[np.arange(t)[:,None],np.arange(k)^(1<<focus[:,None])]
        trans=((1-boundary[:,None])*prob+boundary[:,None]*alt)[:,xor]
        # Joint subset, assembly reversal, bridge endpoint memory.
        f=np.arange(4)%2
        mem=np.arange(4)//2
        starts=np.zeros(t,bool)
        starts[p.bridge[p.bridge[:,s]>=0,s]]=True
        save=np.where(starts[:,None,None],f,mem[:,None])
        parity=p.parity[:,s,None,None]
        phase=np.where(f[:,None]!=f,p.flip[:,s,None,None],1-p.flip[:,s,None,None])
        phase*=np.where(parity<0,1,np.where(parity==(mem[:,None]^f),.988,.012))
        phase*=save==mem
        a=p.anchor[:,s,None]
        phase*=np.where(a<0,1,np.where(a==f,.955,.045))[:,None]
        first=(masks[None]==f[:,None,None])
        mark=p.marker[:,None,None,:,s]
        err=p.error[:,None,None,:,s]
        emit=np.where(mark<0,1,np.where(mark==first,1-err,err)).prod(-1)
        for j,c in enumerate(p.tracked):
            tag=p.trace[:,j,None]
            wt=left[:,j,None] if not s else 1-left[:,j,None]
            emit*=np.where(tag<0,1,(1-wt)*.5+wt*np.where(tag==masks[:,c],.963,.037))[:,None]
        fw=np.empty_like(emit)
        fw[0]=phase[0,0,:,None]*emit[0]
        fw[0]/=fw[0].sum()
        for i in range(1,t):
            a=phase[i].T@fw[i-1]@trans[i]*emit[i]
            fw[i]=a/a.sum()
        back=1.
        for i in range(t-1,-1,-1):
            post=fw[i]*back
            post/=post.sum()
            o[i,:,s]=post.sum(0)@(1-masks)
            local[i,:,s]=post.ravel()@first.reshape(-1,n)
            if i:
                m=phase[i]@(back*emit[i])
                edge=(fw[i-1].T@m)*trans[i]
                d[i,:,s]=(edge/edge.sum()).ravel()@masks[xor.ravel()]
                back=m@trans[i].T
                back/=back.sum()
    w=local*p.orient[:,None]+(1-local)*(1-p.orient[:,None])
    pair=np.stack([w[:,:,0],1-w[:,:,0]],-1)[:,:,:,None]*np.stack([w[:,:,1],1-w[:,:,1]],-1)[:,:,None,:]
    q=(like*pair.reshape(t,n,4,1)).sum(2)
    q/=q.sum(-1,keepdims=True)
    q[~p.valid]=np.eye(13)[0]
    return o.clip(0,1),d.clip(0,1),q
