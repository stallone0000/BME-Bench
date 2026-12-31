from functools import lru_cache


@lru_cache(maxsize=1)
def schedules():
    # Hypotheses are independent of the subject and contain no recordings.
    bank = []
    for duration in range(6, 11):
        for start in range(1, 15):
            for pause in range(1, 16-start):
                for a in (1, 2):
                    for d in (3, 4):
                        for left, right in ((a,d),(d,a)):
                            path = np.zeros(32, dtype=int)
                            path[start:start+duration] = left
                            path[start+duration+pause:start+pause+16] = right
                            bank.append(path)
    return np.array(bank).T.copy()


def condition(head,x,cov,missing):
    # Likelihood of signed episodes versus baseline using load estimates
    # after fitting the clock, lead geometry and pulse nuisance terms.
    states = schedules()
    if not hasattr(head, 'weights'):
        head.weights = np.zeros(states.shape[1])
        head.beat = 0
        head.amplitudes = np.array([.13,-.13,.13,-.13])
        head.support = np.ones(4)
    choices = np.zeros((5,2))
    choices[1:3,0] = head.amplitudes[:2]
    choices[3:,1] = head.amplitudes[2:]
    sigma = .045 if missing else .032
    estimates = x[21:23].copy()
    err = (choices*.91-estimates)/sigma
    score = -.5*np.sum(err**2,axis=1)
    index = states[head.beat]
    head.beat += 1
    # A single retained contact artifact must not lock out other paths.
    head.weights += np.maximum(score-score.max(),-6.)[index]
    head.weights -= head.weights.max()
    mass = np.bincount(index,weights=np.exp(head.weights),minlength=5)
    mass /= mass.sum()
    selected = np.argmax(mass)
    target = choices[selected].copy()
    if selected:
        k = (selected-1)//2
        estimate = np.copysign(np.clip(estimates[k]*np.sign(target[k]),.075,.20),target[k])
        mix = .18 if missing else .55
        target[k] += mix*(estimate-target[k])
        if not missing:
            i = selected-1
            head.support[i] += mass[selected]
            head.amplitudes[i] += mass[selected]*(estimate-head.amplitudes[i])/head.support[i]
    # Conditional correction to the background and vascular estimates.
    target = .83*target + .17*(mass @ choices)
    gain = np.linalg.solve(cov[21:23]+np.eye(2)*.00008, target-estimates)
    x[23:] += cov[23:] @ gain
    x[21:23] = target


