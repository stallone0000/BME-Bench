from pathlib import Path
p = next(Path('tasks').glob('bme-115-*/tests/sessions.py'))
s = (Path('easy-pool')/(p.parents[1].name+'__round-0')/'tests/sessions.py').read_text()
s=s.replace("['contact', 'blink', 'motion', 'burst', 'blackout', 'combined']", "['bridge', 'blink', 'motion', 'burst', 'blackout', 'combined']").replace('756293+index*817','1258743+index*1091')
s=s.replace('    sigma = rng.uniform(.32,.66,(20,1))','''    sigma = rng.uniform(.19,.39,(20,1))
    # Horizontal and vertical nearest neighbors, with an actual hole at FCz.
    left, right = np.where(np.triu(((xy[:,None]-xy)**2).sum(2)==1))
    edges = np.eye(20)[left]-np.eye(20)[right]
    reset = int(rng.integers(2,5))''')
s=s.replace('        pilot = rng.uniform(3.7,5.2)*np.sin(2*np.pi*rng.uniform(68,99)*t+rng.uniform(-3,3))','''        if j in (0, reset):
            wet = rng.random(len(edges)) < (.65 if family in (0,5) else .36)
            h = rng.uniform(.005,.065,len(edges)) + wet*rng.uniform(.16,.54,len(edges))
            transfer = np.linalg.inv(np.eye(20) + (edges.T*h)@edges)
            delay = rng.uniform(.03,.42,(20,1))
            base = rng.uniform(.82,1.23,(20,1))
            prev = np.zeros((20,1))
            start_gain = base
            pilot = 5.6*np.sin(2*np.pi*64*t)
            injected = pilot+9*np.sin(2*np.pi*(76+2*np.arange(20)[:,None])*t)
        else:
            pilot = np.zeros_like(t)
            injected = 0.
        raw = transfer@(x+injected)
        settled = (1-delay)*raw + delay*np.column_stack((prev,raw[:,:-1]))
        prev = raw[:, -1:]''')
s=s[:s.index('        g = rng.')] + '''        preamp = settled + rng.normal(0,.23,(20,9))@basis*eye + rng.normal(0,.19,(20,9))@basis*motion
        # Each 0.5 s detector block programs the next gain target.
        knots = [start_gain]
        for block in np.hsplit(preamp,8):
            target = base*(.60+.69/(1+np.mean(block**2,axis=1,keepdims=True)/36))
            knots.append(.42*knots[-1]+.58*target)
        start_gain = knots[-1]
        gain = np.hstack(knots)@basis
        y = gain*preamp
''' + s[s.index('        y += sigma'):]
s=s.replace('        valid[abs(y)>62]', '''        if not pilot.any():
            # A wireless bank can be silent through an appreciable AGC change.
            off = rng.integers(0,810)
            bank = rng.integers(0,16)
            valid[bank:bank+4,off:off+rng.integers(68,199)] = False
        valid[abs(y)>48]''')
p.write_text(s)
