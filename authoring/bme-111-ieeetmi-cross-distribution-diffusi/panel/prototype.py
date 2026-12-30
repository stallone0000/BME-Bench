from pathlib import Path
import shutil
for i in [8,9]:
 p=Path('p'+str(i))
 shutil.copytree('original',p,dirs_exist_ok=True)
 f=p/'recover.py'
 s=f.read_text().replace('    start =','''    if stage == 3 and not follow:
        # Identify dominant material levels from the current pair. Restart
        # uncertain edges from the nearest supported plateau.
        from scipy.ndimage import gaussian_filter1d
        hist, edges = np.histogram(z[support], bins=500, range=(0.,2.5))
        density = gaussian_filter1d(hist.astype(float), 2.)
        peaks = np.flatnonzero((density[1:-1] > density[:-2]) &
                               (density[1:-1] >= density[2:]) &
                               (density[1:-1] > 1.5)) + 1
        if len(peaks):
            centers = edges[peaks]+.0025
            key = z + .25*(z[::-1]-z)*support[::-1]
            near = centers[np.abs(key[...,None]-centers).argmin(-1)]
            z = np.where(support & (abs(near-z)<.32), near, z)
    start =''').replace('3, 0, 1.5','3, 0, .8').replace('det.b,0,1.5','det.b,0,.8')
 if i==9:s=s.replace('165,205,205,230','115,140,135,160').replace('65,70,80,95','45,50,60,75')
 f.write_text(s)
