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
# Binary digits in parental or tracking order.
PAIRS = (np.arange(4)[:,None] >> [1,0]) & 1


def phase_model(p):
    # The first two digits hold the last left endpoints on each side.
    # The other two digits hold the current assembly reversals.
    T = len(p.pos)
    write = np.zeros((T,2),int)
    ends,sides = np.where(p.bridge>=0)
    write[p.bridge[ends,sides],sides] = 1
    memory = np.repeat(PAIRS,4,axis=0)
    state = np.tile(PAIRS,(4,1))
    dest = np.where(write[:,None,None],state[None,None],memory[None,:,None])
    keep = (dest==memory[None,None]).all(-1)
    flip = p.flip[:,None,None]
    tr = keep*np.where(state[:,None]!=state,flip,1-flip).prod(-1)
    anchor = np.where(p.anchor[:,None]<0,1.,
                      np.where(p.anchor[:,None]==state,.955,.045))
    link = np.where(p.parity[:,None,None]<0,1.,
                    np.where(p.parity[:,None,None]==(memory[:,None]^state),.988,.012))
    return tr*anchor.prod(-1)[:,None,:]*link.prod(-1)


def factors(p,like):
    T,N = p.valid.shape
    K = len(p.bits)
    # Ordered codes for listed pairs in a family. Complement by side to
    # enumerate the four assignments shared by all siblings.
    code = p.bits @ (4**np.arange(N-1,-1,-1))
    address = (2*code[:,None]+code).ravel()
    perm = np.arange(4)[:,None]*((4**N-1)//3) ^ address
    orient = np.where(PAIRS,p.orient[:,None],1-p.orient[:,None]).prod(-1)
    bias = np.column_stack([p.slip*.5,1-p.slip,p.slip*.5])
    clone = np.column_stack([1-p.mosaic,p.mosaic*p.allele,p.mosaic*(1-p.allele)])
    assay = (bias[:,:,None]*clone[:,None,:]).reshape(T,1,1,9)
    for j in range(N):
        term = like[:,:,j].reshape(T,4,1,4,9)
        assay = (assay[:,:,:,None,:]*term).reshape(T,4,-1,9)
    repeat = (assay.sum(-1)[:,:,perm]*orient[:,None,:,None]).sum(2)
    match = p.marker[:,:,None,:]==p.bits.T[None,:,:,None]
    snp = np.where(p.marker[:,:,None,:]<0,1.,
                   np.where(match,1-p.error[:,:,None,:],p.error[:,:,None,:])).prod(1)
    tag = p.link[:,p.tracked]
    g4 = np.where(PAIRS,1-tag[:,None],tag[:,None]).prod(-1)
    emission = repeat*g4[...,None]*(snp[:,:,0,None]*snp[:,None,:,1]).reshape(T,1,-1)

    # An index into the inherited subset table for each conversion and phase.
    masks = p.bits @ (1 << np.arange(N))
    reverse = np.argsort(masks)
    allbits = K-1
    conversion = np.zeros((N+1,3,2),int)
    conversion[:N,1,0] = conversion[:N,2,1] = 1 << np.arange(N)
    xor = conversion[:,:,None,:] ^ (PAIRS*allbits)
    idx = reverse[masks ^ xor[...,None]]
    index = (K*idx[...,0,:,None]+idx[...,1,None,:]).reshape(N+1,3,4,-1)
    # The descendant origin assay is in the canonical donor frame.
    trace = np.ones_like(emission)
    for k,j in enumerate(p.tracked):
        obs = p.trace[:,k,None,None]
        truth = np.where(PAIRS[:,k,None],np.tile(p.bits[:,j],K),np.repeat(p.bits[:,j],K))
        trace *= np.where(obs<0,1.,np.where(obs==1-truth,.963,.037))
    return emission,trace,index,repeat,orient,perm,assay


def backbone(p):
    T,N = p.valid.shape
    r = p.switch[:,:,None,None]
    trans = r**p.changes*(1-r)**(N-p.changes)
    # Contrast depends on the XOR of two sibling changes, not on phase.
    masks = p.bits @ (1 << np.arange(N))
    diff = np.arange(len(masks))[:,None] >> np.arange(N) & 1
    reports = p.contrast.transpose(0,2,1)
    rel = diff ^ diff.T[p.peer.transpose(0,2,1)].swapaxes(-1,-2)
    likelihood = np.where(reports[:,:,None]<0,1.,
                          np.where(reports[:,:,None]==rel,.976,.024)).prod(-1)
    return trans*likelihood[:,:,masks[:,None]^masks]


def tracts(p):
    # Outside a candidate window collapse all histories. Inside use
    # unstarted, first paternal/maternal, continued paternal/maternal, spent.
    for t,child in enumerate(p.focus):
        prev = 6 if t and p.focus[t-1]>=0 else 1
        if child<0:
            yield np.ones((prev,1))
        else:
            x = np.zeros((6,6))
            h,b,q = p.start[t],p.paternal[t],p.extend[t]
            x[0,:3] = 1-h,h*b,h*(1-b)
            x[1,3] = x[2,4] = x[5,5] = 1
            x[3,3] = x[4,4] = q
            x[3:5,5] = 1-q
            yield x[:prev]


def normalize(a):
    return a/a.sum()


def infer(p,evidence):
    like,conditional = evidence
    T,N = p.valid.shape
    K = len(p.bits)
    L = K*K
    emission,trace,index,repeat,orient,perm,assay = factors(p,like)
    phase = phase_model(p)
    tract = list(tracts(p))
    r = p.relay[:,None,None,:]
    relay = np.where(PAIRS[:,None]!=PAIRS,r,1-r).prod(-1)
    trans = backbone(p)
    mismatch = (p.bits[:,None]!=p.bits).reshape(-1,N).astype(float)
    path = np.array([0,1,2,1,2,0])

    from functools import lru_cache

    @lru_cache(maxsize=12 if N==5 else T)
    def observe(t):
        idx = index[p.focus[t],:3 if p.focus[t]>=0 else 1]
        base = emission[t][:,idx].transpose(1,2,0,3)
        tags = trace[t][:,idx[:,0]].transpose(1,0,2)
        return (base*tags[:,None])[path[:tract[t].shape[1]],None]

    # Message dimensions: tract, previous bridge starts, phase, relay, subsets.
    def advance(t,prev):
        tr = tract[t]
        if t==0:
            pred = tr[0,:,None,None,None,None]*phase[0,0].reshape(1,4,4,1,1)
        else:
            dad,mom = trans[t]
            v = tr.T @ prev.reshape(len(tr),-1)
            v = dad @ v.reshape(-1,K,K) @ mom
            v = relay[t] @ v.reshape(-1,4,L)
            v = phase[t].T @ v.reshape(-1,16,4*L)
            pred = v.reshape(-1,4,4,4,L)
        return normalize(pred*observe(t))

    # Recompute within checkpoint blocks on the largest sibships.
    stride = 12 if N==5 else 1
    checkpoints = {0:None}
    prev = None
    for t in range(T):
        prev = advance(t,prev)
        if (t+1)%stride==0:
            checkpoints[t+1]=prev
    future = np.ones_like(prev)
    origin = np.empty((T,N,2))
    interval = np.zeros_like(origin)
    local = np.empty_like(repeat)
    for t in reversed(range(T)):
        if stride==1:
            fwd = checkpoints[t+1]
            left = checkpoints[t]
        else:
            if t==T-1 or (t+1)%stride==0:
                first = t//stride*stride
                block = [checkpoints[first]]
                for i in range(first,t+1):
                    block.append(advance(i,block[-1]))
            left,fwd = block[t-first:t-first+2]
        post = normalize(fwd*future)
        donor_index = index[p.focus[t],path[:len(post)],0]
        joint = np.take_along_axis(post.sum((1,2,3)),donor_index,axis=-1)
        marginal = joint.sum(0).reshape(K,K)
        origin[t,:,0] = marginal.sum(1) @ p.bits
        origin[t,:,1] = marginal.sum(0) @ p.bits
        # The canonical-to-local donor permutation is its own inverse.
        idx = index[p.focus[t],path[:len(post)]]
        by_state = post.sum(1)
        if len(post)>1:
            by_state[:3] += by_state[[5,3,4]]
            by_state = by_state[:3]
            idx = idx[:3]
        local[t] = np.take_along_axis(by_state,idx[:,:,None],axis=-1).sum((0,1))
        if t:
            dad,mom = trans[t]
            v = future*observe(t)
            v = phase[t] @ v.reshape(-1,16,4*L)
            v = relay[t] @ v.reshape(-1,4,L)
            following = v.reshape(len(post),-1)
            v = tract[t] @ following
            right = v.reshape(-1,K,K)
            left = left.reshape(-1,K,K)
            mid = right @ mom
            paternal = dad*(left.transpose(0,2,1).reshape(-1,K).T @
                             mid.transpose(0,2,1).reshape(-1,K))
            maternal = mom*(left.reshape(-1,K).T @ (dad @ right).reshape(-1,K))
            for side,edge in enumerate((paternal,maternal)):
                interval[t,:,side] = normalize(edge).ravel() @ mismatch
            # Toggle the edge indicator at a donor boundary. A simultaneous
            # backbone change and donor switch cancel, so add signed mass.
            child = max(p.focus[t-1],p.focus[t])
            if child>=0:
                tr = tract[t]
                before = left.reshape(len(tr),-1)
                norm = paternal.sum()
                sign = 1-2*mismatch[:,child].reshape(K,K)
                for side in range(2):
                    mask = path==1+side
                    edges = tr*(mask[:len(tr),None]!=mask[None,:len(post)])
                    rows = np.flatnonzero(edges.any(1))
                    if len(rows):
                        x = (edges[rows] @ following).reshape(-1,K,K)
                        y = (dad*sign) @ x @ mom if not side else dad @ x @ (mom*sign)
                        interval[t,child,side] += np.sum(before[rows]*y.reshape(len(rows),-1))/norm
            future = normalize(dad @ mid).reshape(-1,4,4,4,L)

    # Split mass among assignments, assay offsets and parental clones.
    cavity = local/repeat
    mass = np.zeros_like(cavity)
    for w,idx in zip(orient.T,perm):
        mass[:,:,idx] += w[:,None,None]*cavity
    listed = mass[...,None]*assay
    event = np.empty((T,N,13))
    for j in range(N):
        marg = listed.reshape(T,4,4**j,4,-1,9).sum((2,4))
        event[:,j] = np.einsum('ti,tie->te',marg.reshape(T,-1),
                                conditional[:,:,j].reshape(T,-1,13))
    event[~p.valid] = np.eye(13)[0]
    return tuple(a.clip(0.,1.) for a in (origin,interval,event))
