from pathlib import Path
p=Path('a-controls/odds/consensus.py')
s=p.read_text().replace('    sing,pairs = link(*classify(), np.sqrt(odds*.28/.72))','''    # Partially condition on the known doublet total. The first pass gives
    # the local slope of the occupancy curve, ignoring barcode covariance.
    # Temper this correction because rows in each matching are dependent.
    target = 2*round(m/2*prior)
    mass = pairs.sum((1,2,3,4))
    correction = (target-mass.sum())/max(1.,mass @ (1.-mass))
    adjusted = np.sqrt(odds*.28/.72)*np.exp(.30*np.clip(correction,-1,1))
    sing,pairs = link(*classify(), adjusted)''')
p.write_text(s)
