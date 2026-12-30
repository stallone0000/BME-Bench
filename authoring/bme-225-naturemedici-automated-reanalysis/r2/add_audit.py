from pathlib import Path
p=Path('tests/workloads.py')
s=p.read_text().replace("if rng.random() < cfg['p_confirmed'] and D[i] == 0:", "if rng.random() < cfg['p_confirmed']:\n                D[i] = 0")
k=s.index('    return exact_cases, large_cases')
s=s[:k]+'''    # Joint law, QC ambiguity, abrupt relabeling and perfect observations.
    for j in range(24):
        n = [6,6,6,11][j%4]
        name,c = make_exact_case(f'f3_rack_{j:02d}',n,6,bool(j%2),
                                 force_zero_depth=j%3!=1,error_free=j%5==0,
                                 empty_pairs=j==9)
        c['focus']=sorted(rng.sample(range(n),6 if j%4!=3 else 4))
        c['rounds'][0]['flip']=rng.choice([0.,.08,.2])
        for i,site in enumerate(c['sites']):
            qc=[1.]*6
            qc[rng.randrange(6)]=rng.choice([1.,4.,20.])
            counts=[[4,rng.choice([0,0,1,2])] for _ in range(3)]
            site['rack']=[rng.choice([0.,1.,.04,.15]),qc,counts]
        exact_cases.append((name,c))
    exact_cases.append(('f3_uniform_law_tie',dict(
        chrom='4',gene='G1',affected=False,sites=[_base_site(20+i) for i in range(6)],
        focus=list(range(6)),fragments=[],molecules=[],orders=[],
        rounds=[dict(slots=1,flip=.07,green=True,ratings=[['Unknown',0]]*6)])))
''' +s[k:]
p.write_text(s)
