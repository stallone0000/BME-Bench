from pathlib import Path
import sys
s=Path('pilot.sh').read_text()
s=s.replace('        old_amp =', '        live_amp = p[:,5].copy()\n        old_amp =').replace('p[:,5] = p[:,5].clip(.002,.38)','p[:,5] = live_amp.clip(.001,.38)')
s=s.replace('        damping[:,5] *= .025 if it < 5 else .075','''        damping[:,5] *= .015 if it < 5 else .025''')
s=s.replace('        prob = expit(8.2*(amp-.49)-.25*np.sum(z*z,axis=1))','''        # Current support depends on compatibility with the expected
        # displacement and the significance of the fitted amplitude.
        deviation = np.sum(z*z,axis=1)
        prob = expit(10*(amp-.49)-.21*deviation)
    # Apply amplitude shrinkage conditional on presence, preserving
    # uncertainty in the support weights of low signal observations.
    peak = p[:,5]
    var = (2*sig)**2 / np.sum(J[:,5]**2*wt,axis=1).clip(.1)
    prior_var = (.21*live[:,5])**2
    p[:,5] = live[:,5] + (peak-live[:,5])*prior_var/(prior_var+var)''')
s=s.replace('    for group in np.unique(groups):','    for group in np.unique(groups):')
Path(sys.argv[1],'solution/solve.sh').write_text(s)
