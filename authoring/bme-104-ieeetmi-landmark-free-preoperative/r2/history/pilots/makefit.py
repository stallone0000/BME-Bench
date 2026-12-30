from pathlib import Path
from textwrap import dedent,indent
task=Path('tasks')/Path(__file__).resolve().parents[1].name
base=Path('easy-pool')/(task.name+'__round-1')
s=(base/'solution/fit.py').read_text()
content=s[:s.index('def mechanics(')]+'''
def phases(frame):
    row = np.nonzero(frame['depth'])[0]
    code = frame['line'][row]
    for tau in (-1,1):
        take = code==tau
        pick = take[frame['sample']]
        yield dict(frame, depth=frame['depth']*(frame['line']==tau)[:,None],
                   cloud=frame['cloud'][take], target=frame['target'][pick],
                   dst=frame['dst'][pick],sample=(take.cumsum()-1)[frame['sample'][pick]])


def midpoint(views):
    (a,u,x,_),(b,v,y,_) = views
    half = .5*Rotation.from_matrix(v@u.T).as_rotvec()
    return np.sqrt(a*b),Rotation.from_rotvec(half).as_matrix()@u,(x+y)/2


def state(frame,front,rate,commit):
    # The three probe equations identify a vector-valued nonlinear compliance.
    global history
    if int(frame['epoch'])==0:
        history = (np.zeros(3),[],[])
    lag,loads,forces = history
    drive = np.r_[frame['load'],frame['pressure']]+.56*rate+.92*lag+.24*np.tanh(front[:3])
    offset = .42*np.tanh(front[3:9]-frame['memory'][16:])
    if len(front)==22:
        bed = front[16:]
        if commit:
            loads.append(drive)
            forces.append(bed+.24*bed**3-offset)
    else:
        gain = np.linalg.solve(loads,forces)
        force = drive@gain+offset
        bed = force.copy()
        for _ in range(8):
            bed -= (bed+.24*bed**3-force)/(1+.72*bed**2)
    if commit:
        history = (.74*lag+.26*rate,loads,forces)
    return np.r_[front[:16],bed]


def equations(frame,x,B,active,view,c,reg,it):
    s,r,t,drift = view
    f,k,d = (frame[key] for key in ('F','K','depth'))
    target = frame['cloud']
    rays = target/target[:,2,None]
    sensor = frame['sensor']
    nb = 6
'''+indent(dedent(s[s.index('        q = (x+B@c)'):s.index('        step = np.linalg.solve(H+')]),'    ')+'''
    return H+np.diag(prior+.0001),rhs


def solve(frame,initial):
    pair,x,B,views,c,rate = prepared
    active = len(c)
    phase = 6*frame['material']
    residual = np.concatenate([np.eye(3)*fn(phase)[:,:,None] for fn in (np.sin,np.cos)],2)
    B = np.concatenate([B[:,:,:active],residual],2)
    c = np.r_[c,np.zeros(6)]
    nb,s = 6,initial[0]
'''+s[s.index('    reg = np.r_'):s.index('    sensor = detector(frame)')]+'''
    # Two pose and calibration blocks, one midpoint field and a rate block.
    # Map local normal equations into these common coordinates.
    size = 22+len(c)+3
    maps = []
    for i in range(2):
        M = np.zeros((11+len(c),size))
        M[:7,i*11:i*11+7] = np.eye(7)
        M[-4:,i*11+7:i*11+11] = np.eye(4)
        M[7:-4,22:-3] = np.eye(len(c))
        M[7:10,-3:] = (2*i-1)*np.eye(3)
        maps.append(M)
    for it in range(20):
        H = np.zeros((size,size))
        rhs = np.zeros(size)
        for i,M in enumerate(maps):
            motion = c.copy()
            motion[:3] += (2*i-1)*rate
            A,b = equations(pair[i],x,B,active,views[i],motion,reg,it)
            H += M.T@A@M
            rhs += M.T@b
        delta = np.linalg.solve(H,rhs)
        delta /= max(1.,abs(delta[22:]).max()/.9,abs(delta[[6,17]]).max()/.08)
        for i,M in enumerate(maps):
            step = M@delta
            s,r,t,drift = views[i]
            views[i] = (s+step[6],Rotation.from_rotvec(step[:3]).as_matrix()@r,
                        t+step[3:6],np.clip(drift+step[-4:],-.9,.9))
        c += delta[22:-3]
        c[active:] = np.clip(c[active:],-.06,.06)
        rate += delta[-3:]
        if np.max(abs(delta))<2.e-5 and it>=14:
            break
    s,r,t = midpoint(views)
    angles = Rotation.from_matrix(r@initial[1].T).as_euler('XYZ')
    command = state(frame,c[:active],rate,True)
    return s,angles,t-initial[2],command[:nb],command[nb:]


def balance(frame,initial,idx,w):
    global prepared
    from scipy.spatial import cKDTree
    v = frame['V']
    basis = np.concatenate([frame['bulk'],frame['gate'][:,None,None]*frame['local']],2)
    ref = v + basis@(.65*frame['memory'])
    active = 22 if int(frame['epoch'])<3 else 16
    pair = list(phases(frame))
    views,coefs = [],[]
    for sample in pair:
        sample['sensor'] = detector(sample)
        s,r,t,c,b = bootstrap(sample,ref,basis[:,:,:active],initial,sample['sensor'])
        views.append((s,r,t,b))
        coefs.append(c)
    rate = (coefs[1][:3]-coefs[0][:3])/2
    c = np.mean(coefs,axis=0)
    prepared = pair,ref,basis,views,c,rate
    s,r,t = midpoint(views)
    points = (ref+basis@state(frame,c,rate,False))@r.T+t
'''+s[s.index('    u,_,vt = np.linalg.svd((points'):]
(task/'solution/fit.py').write_text(content)
