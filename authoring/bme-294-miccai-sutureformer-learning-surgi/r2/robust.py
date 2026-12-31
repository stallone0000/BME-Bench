import sys
from pathlib import Path
for p in map(Path,sys.argv[1:]):
    s=p.read_text().replace('        n,label,stats,_ = cv2.connectedComponentsWithStats(mask)','''        if mask.sum() < 55:
            mask = ((b>.36)&(b-r>.012)&(g>.31)).astype('uint8')
        n,label,stats,_ = cv2.connectedComponentsWithStats(mask)''')
    s=s.replace('    for _ in range(3):\n        (x,y),(d1,d2),a = cv2.fitEllipseDirect(cloud)','''    for _ in range(3):
        if len(cloud)<5:
            # If metal is lost, initialize from pins and the jig clock.
            design = np.column_stack([np.ones(len(tips)),unit(phase)])
            initial = np.linalg.lstsq(design,tips,rcond=None)[0]
            U,S,V = np.linalg.svd(initial[1:])
            axes = (U*np.clip(S,.48*radius,radius))@V
            return np.mean(tips-unit(phase)@axes,axis=0), axes
        (x,y),(d1,d2),a = cv2.fitEllipseDirect(cloud)''')
    p.write_text(s)
