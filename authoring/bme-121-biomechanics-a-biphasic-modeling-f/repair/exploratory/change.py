from pathlib import Path
p=Path('tests/verify.py')
s=p.read_text().replace('    ref=fields(w,c,truth,w.sweep(c,truth,loads))','''    fine=dict(c,n=2*c['n'])
    ref=fields(w,fine,truth,w.sweep(fine,truth,loads))
    # Compare cell averages at matching fractional wall depths.
    ref[3]=ref[3][:,1::2]''').replace('    err=np.array','''    for k in (2,4,5):
        ref[k]=ref[k].reshape(8,c['n'],4).mean(axis=2)
        pred[k]=pred[k].reshape(8,c['n'],2).mean(axis=2)
    err=np.array''')
p.write_text(s)
p=Path('tests/workloads.py')
s=p.read_text().replace('    rng = np.random.default_rng(121370+i)','''    rng = np.random.default_rng(121370+i)
    panel = np.random.default_rng(121370 + i)''').replace('rng.uniform([.27','panel.uniform([.27').replace('rng.uniform(.08,.92,8)','panel.uniform(.08,.92,8)').replace('    phase =','''    # Linear clock speed drift about the centre of acquisition.
    bend = rng.choice([-1,1])*rng.uniform(.014,.023)
    phase =''').replace('j[:,None]/period','j[:,None]/period+bend*(j[:,None]-7)**2').replace('0,.015,','0,.0001,')
p.write_text(s)
