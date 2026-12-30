from pathlib import Path
p=Path('../../..')/'tasks'/Path.cwd().parent.name/'solution/fit.inc'
s=Path('joint.inc').read_text()
i=s.index('    # Smooth')
j=s.index('    polarity',i)
spatial=s[i:j].replace('precision =','wave.precision =')
s=s[:i]+s[j:]
s=s.replace('prior*precision','prior*wave.precision')
s=s.replace('def refine(wave, ids, slow, schedule):','def refine(wave, ids, slow, schedule, free_shift=False):').replace('            y -= y.mean()', '''            y -= y.mean()
            if free_shift:
                # Project out the global intercept from the design too.
                J -= J.mean(axis=(0,1))''')
i=s.index('    s = refine(wave,c[')
j=s.index('    f = find_focus',i)
s=s[:i]+spatial+'''
    def evidence(u, sites):
        r = c['picks'][:, -len(sites):] - wave.obs(u,sites)[:,:,None]
        return match(r,.55,np.clip(.5+r.mean()/22,.16,.84),"score")

    # Probe-only calibration with two treatments of the mean timing shift.
    schedule = [12]*5 + [5,4,3,2.5,2,1.5,1.2,1,.85,.7,.6,.55]
    probes = c['probes']
    starts = [refine(wave,probes,np.full(6,1.32),schedule,free)
              for free in (False, True)]
    s = max(starts, key=lambda u: evidence(u, probes))
'''+s[j:]
i=s.index('    def evidence(u):')
j=s.index('    s = refine(wave,ids,max',i)
s=s[:i]+s[j:].replace('key=evidence','key=lambda u: evidence(u, ids)')
p.write_text(s)
