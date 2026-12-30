from pathlib import Path
p=Path('calibration/v2/profiles.py')
s=Path('unseen/profiles.py').read_text().replace("1317179734","1681729")
s=s.replace('rng.uniform(.90,1.10','rng.uniform(.96,1.04').replace('-.016,.016','-.01,.01').replace('(-.4,.4','(-.19,.19').replace('-.018,.018','-.01,.01').replace('rng.uniform(3.4,6.3','rng.uniform(4.1,5.3')
s=s.replace('    bank = np.full','    anatomy = np.random.default_rng([457, i])\n    bank = np.full').replace('rng.normal(0,.034','anatomy.normal(0,.034').replace('rng.normal(0,.023,(4,40))','anatomy.normal(0,.023,(4,40)) + rng.normal(0,.002,(4,40))')
s=s.replace('    for d,p,j in np.ndindex(4,3,4):','''    # A wide scout can find the plane. A narrow zoom needs alignment,
    # but provides better evidence after an in-plane sweep.
    scout = np.array([i%2, 2+(i//2)%2])
    for d,p,j in np.ndindex(4,3,4):''',1)
s=s.replace('        for k in range(5):','''            if j not in scout and not repeat:
                emit[d,p,j,:,w] = .22*emit[d,p,j,:,w]+.78*np.array([.01,.01,.01,.19,.78])
            elif j not in scout:
                emit[d,p,j,:,w] = .44*emit[d,p,j,:,w]+.56*np.eye(3,5)
            elif blocked:
                emit[d,p,j,:,w] = .54*emit[d,p,j,:,w]+.46*np.array([.01,.01,.01,.12,.85])
            elif d==0:
                emit[d,p,j,:,w] = .82*emit[d,p,j,:,w]+.18*np.array([.1,.1,.1,.65,.05])
        for k in range(5):''')
s=s.replace('            seconds[d,p,j,k] = np.round(speed*(base[j]+3*switch+strain*8+1.8*(k>=3)),1)','''            if j in scout:
                target = np.array([.92,.04,.04]) if k<4 else np.eye(3)[plane]
                move[d,p,j,k] = .25*move[d,p,j,k]+.75*target
            setup = 5.9*switch + (3.4 if j not in scout and not repeat else 0.)
            seconds[d,p,j,k] = np.round(speed*(base[j]+setup+strain*8+1.8*(k>=3)),1)''')
s=s.replace('    strain[:,::2,0]', '    strain[:,::2,0]').replace('    lag[1::2] += 4.8','    lag += 5.4\n    lag[scout] -= 6.8').replace('    power = np.array([.37,.54,.42,.49]) + rng.uniform(-.01,.01,4)\n    if i%2:\n        power = power[::-1].copy()','    power = .535 + rng.uniform(-.01,.01,4)\n    power[scout] -= .17')
s=s.replace('    service = SCALES[i]','    service = 3.5')
p.write_text(s)
