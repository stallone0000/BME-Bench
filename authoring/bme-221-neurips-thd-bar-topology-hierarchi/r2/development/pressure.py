from pathlib import Path
import sys
t=Path(sys.argv[1])
v=t/'tests/workloads.py'
s=Path('r2/pairs/tests/workloads.py').read_text()
s=s.replace('idx % 5 == 0, 36, (4*(idx // 5) + idx % 5 - 1) % 36','idx % 3 == 0, 30, (2*(idx // 3) + idx % 3 - 1) % 30').replace('np.zeros(37','np.zeros(31').replace('np.ones(37)','np.ones(31)').replace('random(36)','random(30)').replace('[.72,1.,1.39]','[.78,1.,1.28]')
s=s.replace('        "Drift": 14,','        "Drift": 17,').replace('        "Reseating": 12,','        "Reseating": 17,').replace('        "Impulses": 10,','        "Impulses": 16,').replace('        "Combined": 14,','        "Combined": 18,')
s=s.replace('s1 = int(rng.integers(2, 8))','s1 = int(rng.integers(0, 4))')
s=s.replace('    contribs = compute_contribs(book, kernels)\n\n    h =','''    # Vary orientation while maintaining a calibrated scale response.
    for k,scale in enumerate(p["scale_gains"]):
        u,_,vh = np.linalg.svd((kernels[k]+np.eye(6))/2)
        kernels[k] = 2*scale*(u@vh)-np.eye(6)
    contribs = compute_contribs(book, kernels)

    h =''')
v.write_text(s)
v=t/'solution/encoder.inc'
s=Path('r2/pairs.inc').read_text().replace('rows%5','rows%3').replace('(4*(ix//5) + ix%5 - 1)%36','(2*(ix//3) + ix%3 - 1)%30').replace('np.eye(36)[lane]','np.eye(30)[lane]').replace('(36,7,3)','(30,7,3)').replace('np.arange(36),lag','np.arange(30),lag').replace('(36,21)','(30,21)').replace('[.72,1.,1.39]','[.78,1.,1.28]')
v.write_text(s)
