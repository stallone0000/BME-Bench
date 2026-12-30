import numpy as np

# PLAX & PSAX degradation, late fatigue, motion persistence, switching loss,
# calcium bloom, low conspicuity, acquisition-time factor
PROFILES = [
 (.06,.17,.03,.88,.07,.01,.04,1.00),
 (.18,.04,.08,.79,.03,.05,.01,.96),
 (.03,.05,.22,.86,.12,.00,.08,1.05),
 (.12,.10,.10,.95,.04,.09,.00,.90),
 (.05,.09,.14,.52,.14,.03,.04,1.15),
 (.08,.05,.12,.82,.01,.12,.00,.92),
 (.08,.10,.01,.62,.06,.00,.13,1.04),
 (.14,.08,.07,.94,.15,.03,.02,1.03),
 (.04,.16,.13,.60,.10,.06,.03,1.10),
 (.09,.11,.04,.74,.22,.02,.07,.95),
 (.02,.08,.18,.90,.13,.04,.04,1.18),
 (.11,.03,.16,.71,.08,.07,.06,1.01),
]


def norm(a):
    return a / a.sum(-1, keepdims=True)


def scenario(i, seed):
    rng = np.random.default_rng([seed, i])
    long, short, fatigue, persistence, shift, bloom, faint, speed = PROFILES[i]
    prior = np.array([[.70,.21,.09],[.16,.67,.17],[.08,.21,.71]])
    window = np.array([[.52,.39,.09],[.30,.22,.48],[.44,.28,.28]])
    window = np.roll(window, i % 3, 0)
    prior = norm((prior[:,:,None]*window[:,None,:]*rng.uniform(.96,1.04,(3,3,3))).reshape(3,9)).reshape(3,3,3)

    # Feature phantoms at the normalized cosine interface. Weak evidence
    # combines adjacent phenotypes with high uncertainty activation.
    centres = np.array([[1,.17,.03,.1],[.15,1,.15,.2],[.03,.18,1,.11],[.28,.36,.30,.96]])
    anatomy = np.random.default_rng([457, i])
    bank = np.full((4,5,40),.5,np.float32)
    for j in range(4):
        signal = centres + anatomy.normal(0,.034,(4,4))
        signal[3,(i+j)%3] += .12
        bank[j,:4] += .19 * np.repeat(signal,10,axis=1) + anatomy.normal(0,.023,(4,40)) + rng.normal(0,.002,(4,40))
    emit = np.empty((4,3,4,3,3,5))
    move = np.empty((4,3,4,5,3,3))
    seconds = np.empty((4,3,4,5))
    view_loss = rng.uniform(-.006,.006,4)
    base = np.array([7,9,8,9])+rng.uniform(-.13,.13,4)
    # A wide scout can find the plane. A narrow zoom needs alignment,
    # but provides better evidence after an in-plane sweep.
    scout = np.array([i%2, 2+(i//2)%2])
    for d,p,j in np.ndindex(4,3,4):
        plane = 1+j//2
        switch = p != 0 and p != plane
        repeat = p == plane
        strain = fatigue*(d/3)**1.6
        loss = (long,short)[plane-1]+view_loss[j]+strain+shift*switch
        for w in range(3):
            blocked = w == plane
            q = np.clip(loss+.34*blocked+.05*repeat,.025,.82)
            drop = .018+.32*q**1.4
            uncertain = .03+.36*q
            # Motion restriction and calcification may disagree by one grade.
            confuse = .045+.38*q
            confusion = np.array([[1-confuse-bloom,confuse+bloom,.006+.025*q],
                   [.68*confuse+faint,1-1.34*confuse-faint-bloom,.66*confuse+bloom],
                   [.008+.022*q,confuse+faint,1-confuse-faint]])
            emit[d,p,j,:,w,:3] = norm(confusion)*(1-drop-uncertain)
            emit[d,p,j,:,w,3:] = [uncertain, drop]
            if j not in scout and not repeat:
                emit[d,p,j,:,w] = .22*emit[d,p,j,:,w]+.78*np.array([.01,.01,.01,.19,.78])
            elif j not in scout:
                emit[d,p,j,:,w] = (.74 if d==1 else .22)*emit[d,p,j,:,w]+(.26 if d==1 else .78)*np.eye(3,5)
            elif blocked:
                emit[d,p,j,:,w] = .54*emit[d,p,j,:,w]+.46*np.array([.01,.01,.01,.12,.85])
            elif d<2:
                emit[d,p,j,:,w] = .69*emit[d,p,j,:,w]+.31*np.array([.1,.1,.1,.65,.05])
        for k in range(5):
            target = np.array([.64-strain,.18,.18])
            target[plane] += strain + (k>=3)*.40 + .12*repeat
            stay = persistence*(.68 if switch else 1.)*(.80 if k==4 else 1.)
            move[d,p,j,k] = stay*np.eye(3)+(1-stay)*norm(target)
            if j in scout:
                target = np.array([.92,.04,.04]) if k<4 else np.eye(3)[plane]
                move[d,p,j,k] = .25*move[d,p,j,k]+.75*target
            setup = 5.9*switch + (3.4 if j not in scout and not repeat else 0.)
            seconds[d,p,j,k] = np.round(speed*(base[j]+setup+strain*8+1.8*(k>=3)),1)

    regime = i // 2
    # Patient-dependent loss of contact, especially at intermediate excursions.
    if regime == 3:
        # Respiratory settling. Early motion obscures long-axis morphology.
        # A short-axis zoom is most informative late in a continuous sweep.
        obscured = np.array([.05,.08,.05,.36,.46])
        for d,p,j in np.ndindex(4,3,4):
            if j<2:
                clarity = .09 if d<2 else .52
            elif j in scout:
                clarity = .72 if d<2 else .87
            elif p!=2:
                clarity = .22
            else:
                clarity = 1.
                if d>=2:
                    emit[d,p,j] = .06*emit[d,p,j]+.94*np.eye(3,5)[:,None,:]
            emit[d,p,j] = clarity*emit[d,p,j]+(1-clarity)*obscured
            if j==scout[1]:
                seconds[d,p,j] -= 2.5*speed
    tilt = rng.uniform(-.40,.40,(3,3,3))
    strain = rng.uniform(.04,.12,(3,4,3))
    strain[:,:,1] += .66 if regime == 2 else .36
    strain[:,::2,0] += .18
    strain[:,1::2,2] += .22
    slip_emit = emit.copy()
    slip_move = move.copy()
    for d,p,j in np.ndindex(4,3,4):
        plane = 1+j//2
        target = np.array([.17,.16,.16])
        target[plane] += .51
        slip_move[d,p,j] = .34*move[d,p,j] + .66*target
        for y in range(3):
            confused = np.array([.03,.18,.03,.29,.31])
            confused[y] += .16
            if regime == 4:
                confused[3] -= .15
                confused[1 if y==2 else 2] += .15
            slip_emit[d,p,j,y] = .46*emit[d,p,j,y] + .54*confused
    if regime == 3:
        j = 5-scout[1]
        slip_emit[2:,2,j] = .78*emit[2:,2,j]+.22*slip_emit[2:,2,j]
    lag = rng.uniform(4.35,5.05,4)
    lag += 5.4
    lag[scout] -= 6.8
    if regime == 0:
        lag += 5.6
    elif regime == 5:
        lag[::2] = 0
    power = .535 + rng.uniform(-.006,.006,4)
    power[scout] -= .17
    energy = power[:,None] * np.array([1.,1.,1.,1.06,1.14])
    tau = np.array([48.,32.]) if regime == 1 else np.array([27.,19.])
    # Each scanner has its own codebook for unflagged observations.
    for j in range(4):
        ix = np.r_[rng.permutation(3),3,4]
        bank[j] = bank[j,ix]
        for arr in (emit,slip_emit):
            arr[:,:,j] = arr[:,:,j][...,ix]
        for arr in (move,slip_move):
            arr[:,:,j] = arr[:,:,j][:,:,ix]
    service = SCALES[i]
    return dict(prior=prior, bank=bank, emit=emit, move=move, seconds=seconds,
                slip_emit=slip_emit, slip_move=slip_move, tilt=tilt, strain=strain,
                energy=energy, tau=tau, lag=lag,
                budget=service*np.array([.09 if regime==4 else .106,.011,.106,(21 if regime==1 else 26)*speed])*np.array([[.21,1.,1.,.50],[1.,1.,1.,1.],[1.,.18,.76,.85]]),
                regular=np.array(24*speed), limit=np.array((36.83 if regime==3 else 54.83)*speed))


SCALES = [5.27, 5.30, 5.55, 5.62, 4.53, 5.17, 4.60, 4.82, 5.01, 6.29, 4.11, 4.78]
SEED = 1246319163
REGIME_SPECS = [
    ("regime_backlog","Long serial processing backlog"),
    ("regime_retention","Slow probe and site cooling"),
    ("regime_slip","Peak loss of contact at intermediate excursion"),
    ("regime_deadline","Short breath hold after delayed respiratory settling"),
    ("regime_artifact","Misleading signatures after contact loss"),
    ("regime_fast","Mixed immediate and queued reports"),
]


def generate_all_profiles():
    return [scenario(i, SEED) for i in range(12)]


def generate_probe_bank():
    return scenario(5, 103571)["bank"]
