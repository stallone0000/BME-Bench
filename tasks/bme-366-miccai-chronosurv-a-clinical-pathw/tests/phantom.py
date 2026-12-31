"""Synthetic multimodal feature and follow-up cohorts."""
import numpy as np
from scipy.special import expit

# composition, missing blood/node/tumor, protocol coupling, encoder noise,
# QC separation, calendar shift, censoring, log hazard tilt
SITES = [
    (.2, .08,.16,.03, .6,.16,.55, .3,.13, .44),
    (-.3,.95,.99,.10, .8,.15,.62,-.4,.09,-.48),
    (.5, .23,.58,.20,1.8,.18,.40, .8,.17, .32),
    (.0, .65,.08,.08,2.5,.14,.30,-.7,.07,-.22),
    (-.5,.15,.92,.26,1.2,.17,.55,-.3,.16, .63),
    (.3, .75,.45,.32, .3,.18,.48, .6,.12,-.59),
    (.4, .02,.03,.01,2.2,.15,.28, .4,.06, .51),
    (-.2,.45,.52,.12,1.6,.16,.70,-.9,.18,-.35),
    (.1, .92,.14,.45, .5,.19,.46,-.2,.15, .22),
    (-.4,.18,.72,.04,2.8,.17,.33, .5,.10,-.54),
    (.6, .55,.24,.18, .9,.14,.60,-.6,.12, .38),
    (-.1,.36,.86,.31, .7,.18,.35, .2,.08,-.39),
]
BRIDGE, FIT, TEST = 1024, 8192, 8192


def cohort(site, seed):
    mix, blood, node, slide, link, noise, separation, shift, censor, tilt = SITES[site]
    r = np.random.default_rng([seed, site])
    n = BRIDGE + FIT + TEST
    # Standardized frailty, primary burden, nodal involvement, inflammatory load
    core = r.normal(size=(n, 4))
    core[:, 1] += mix
    core[:, 2] = .76*core[:, 2] + .52*core[:, 1]
    core[:, 3] = .84*core[:, 3] + .28*core[:, 1] + .24*core[:, 0]
    # Stage-specific deviations shared by contemporaneous measurements
    stage = r.normal(size=(n, 3, 4))
    profiles = np.array([[1.1,.6,.5,1], [.8,1.1,1,.8], [.8,.85,.8,1.2],
                         [.7,1,1.1,.8], [.65,.8,1.2,.85], [.6,1.2,.9,.9]])
    clean = core[:, None]*profiles + .15*stage[:, [0,1,1,2,2,2]]
    clean += r.normal(scale=.14, size=clean.shape)
    d = r.normal(scale=.26, size=(n-BRIDGE, 2, 4))
    present = np.ones((n-BRIDGE, 6), bool)
    logits = np.log(np.array([blood,node,slide])/(1-np.array([blood,node,slide])))
    present[:, [2,4,5]] = r.random((n-BRIDGE, 3)) > expit(
        logits - core[BRIDGE:, 2:3]*[.1,.52,.18])

    # Coexisting extraction versions with correlated adoption across a pathway.
    propensity = r.normal(size=(n, 1))*link + r.uniform(-.6,.6,6)
    propensity[BRIDGE:] += shift
    version = np.argmax(r.gumbel(size=(n,6,3)) + .48*propensity[:,:,None]*np.arange(-1,2), axis=2)
    qc = r.normal(size=(n, 6)) + (version-1)*separation*1.25
    recorded = np.empty_like(clean)
    for k in range(6):
        for v in range(3):
            use = version[:, k] == v
            rot, tri = np.linalg.qr(r.normal(size=(4,4)))
            rot *= np.sign(np.diag(tri))
            gain = r.uniform(.68, 1.38, 4)
            x = clean[use, k] + r.normal(scale=noise, size=(use.sum(),4))
            recorded[use, k] = (x @ rot)*gain + r.normal(scale=.32, size=4)
    observed = recorded[BRIDGE:].copy()
    observed[~present] = 0
    qc[BRIDGE:][~present] = 0
    clean[BRIDGE:][~present] = 0
    d[~present[:, 4:]] = 0
    t = np.linspace(-1, 1, 10)
    a = -2.93 + tilt*t + .22*np.cos(3*t + site) + .18*mix
    b = 1.12 - .46*tilt*t + .19*np.sin(3*t + site)
    inputs = (recorded[:BRIDGE], clean[:BRIDGE], qc[:BRIDGE], observed, qc[BRIDGE:], present)
    return inputs, d, clean[BRIDGE:], a, b, censor, r


def followup(r, latent, censor):
    event = r.random(latent.shape) < expit(latent)
    death = np.where(event.any(1), event.argmax(1), 10)
    lost = np.minimum(9, r.geometric(censor, len(event))-1)
    return np.minimum(death, lost), (death <= lost).astype(np.int64)
