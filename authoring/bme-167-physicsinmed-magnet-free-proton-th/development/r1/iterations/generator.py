from pathlib import Path
p=Path("tests/hidden_suite.py")
s=p.read_text()
s=s.replace('    return cases','''    for _, c in cases:
        n = len(c['couch'])
        c.update(stage=np.zeros(n, int), live=np.ones(c['traces'].shape[:2], int),
                 origin=np.arange(n)*4500., loss=np.ones_like(c['ranges']))
        validate_case_contract(c)
    return cases''')
s=s.replace('        tx = np.arange(-12, 14, 4)','        tx = np.arange(-10, 11, 4)').replace('ty = np.arange(-10, 12, 4)','ty = np.arange(-8, 9, 4)')
s=s.replace('    T_max = 4000.0','    S, G, R = 6, 4, 5\n    T_max = 4000.0')
s=s[:s.index("    # Staggered")]+'''    # Three successive raster passes. New respiratory feedback splits the
    # surviving scenarios twice. A node is a complete paint, not a leaf.
    xgrid = np.linspace(-11, 11, 5)
    ygrid = np.linspace(-9, 9, 4)
    raster = np.array([[x,y] for j,y in enumerate(ygrid)
                       for x in (xgrid if j % 2 == 0 else xgrid[::-1])])
    m = len(raster)
    nodes = [[0,1,2,3,4,5], [0,1,2], [3,4,5], [0,1], [2], [3], [4,5]]
    stage = np.repeat([0,1,1,2,2,2,2],m)
    N = len(stage)
    live = np.zeros((S,N), int)
    for j, group in enumerate(nodes):
        live[group,j*m:(j+1)*m] = 1
    couch = np.vstack([raster if j == 0 else raster[::-1] if j < 3 else raster
                       for j in range(len(nodes))])
    origin = (m*stage + np.arange(N)%m)*4500.
''' +s[s.index("    clock = np.linspace"):]
s=s.replace('        t_good =', '''        # Pass-dependent baseline shift and registration residual.
        node = i // m
        drift = [0., -2.1, 2.1, -3.8, 1.2, -1.3, 3.7][node] * flip_x
        dx_good += drift
        dx_alt += drift
        dx_trap += drift
        couch[i,0] += drift + rng.normal(0, .45)
        t_good =''')
s=s.replace('            bg = dx_good','''            local = nodes[node]
            if s in local and node:
                u_s = (local.index(s) - (len(local)-1)/2) * (1.3 if len(local)==2 else 1.)
            bg = dx_good''')
s=s.replace('    case = dict(\n        hu=hu,','''    # Effective absorber losses for a variable range shifter.
    loss = (.65 + 1.1 * (ranges.max(1)[:,None]-ranges)/np.ptp(ranges,axis=1)[:,None])
    loss *= rng.uniform(.88,1.12,(N,1))
    permutation = rng.permutation(S)
    case = dict(
        stage=stage, live=live[permutation], origin=origin, loss=loss,
        hu=hu,''').replace('clock=clock, traces=traces,','clock=clock, traces=traces[permutation],')
s=s.replace('    validate_case_contract(case)\n    return case','    validate_case_contract(case)\n    return case')
p.write_text(s)
