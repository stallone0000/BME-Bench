"""Synthetic moving anatomy. All lengths in mm."""
import numpy as np

# sectors, angular pitch, axes, displacement, period, orientation, OAR bearing,
# OAR half-width, acceleration, jerk, window fraction, up switch
FAMILIES = [
 (11,1.8,(22,23,18),1.3,3.7, 14, 59,13,.50,.50,.78,5.5),
 (10,2.0,(26,18,20),2.1,4.4, 70,199,16,.42,.65,.82,5.0),
 (12,1.6,(19,24,16),1.8,3.5,130,128,15,.56,.36,.76,6.4),
 (11,1.7,(26,21,17),2.7,4.1,220,303,21,.40,.45,.69,5.7),
 (10,2.0,(21,26,39),5.5,4.3,  7, 30,32,.50,.50,.80,5.5),
 (11,1.8,(23,25,45),6.5,3.4, 45,277,36,.44,.38,.68,6.5),
 (12,1.6,(22,19,40),7.5,3.9,147,140,35,.58,.64,.85,5.8),
 (10,1.9,(26,23,42),4.5,4.9,196, 66,28,.36,.46,.75,5.2),
 ( 8,1.5,(24,20,22),8.0,3.1,185,264,35,.50,.50,.86,5.5),
 ( 9,1.4,(27,22,26),9.0,3.8,110,155,28,.48,.33,.74,6.2),
 ( 8,1.6,(22,25,18),6.0,4.5, 42,159,39,.55,.57,.69,5.1),
 ( 9,1.5,(20,26,30),9.5,3.6,265, 10,34,.40,.38,.79,6.0),
]


def unit(deg):
    rad = np.deg2rad(deg)
    return np.stack([np.cos(rad), np.sin(rad), np.zeros_like(rad)], axis=-1)


def chord(points, directions, origin, axes):
    # Intersect the half ray toward the source with a quadric.
    q = (points[None, :, :] - origin) / axes
    d = directions[:, None, :] / axes
    a = np.sum(d*d, axis=-1)
    b = np.sum(q*d, axis=-1)
    c = np.sum(q*q, axis=-1) - 1
    root = np.sqrt(np.maximum(0, b*b-a*c))
    return np.maximum(0, (-b+root)/a) - np.maximum(0, (-b-root)/a)


def make(i):
    n,pitch,axes,amp,period,angle,bearing,width,acc,jerk,frac,up = FAMILIES[i]
    rng = np.random.default_rng(21103+i*197)
    brain = i < 4
    lung = i >= 8
    stride = 16 if lung else 18
    count = n*stride
    rays = unit(angle + pitch*np.arange(count))
    # Stratified material points sampled in a lobulated target.
    xyz = rng.uniform(-1,1,(2500,3))
    xyz = xyz[(xyz**2).sum(1) < 1][:192]
    xyz[:,0] += .15*np.sin(3*xyz[:,2]+i)
    base = xyz*axes
    center = np.array([8.,-4.,0.] if brain else ([48.,8.,0.] if lung else [3.,-16.,0.]))
    body = np.array([92.,109.,117.] if brain else [173.,127.,237.])
    oars = [(center+unit(bearing)*(max(axes[:2])+width+5), [width,width,1.4*width]),
            (center+unit(bearing+116)*(max(axes[:2])+17), [9.,10.,42.])]
    inserts = [([0.,54.,0.],[23.,14.,24.],-.65)] if brain else [
        ([s*70.,6.,0.],[49.,79.,128.],-.68) for s in (1,-1)]
    inserts += [([0.,-72.,0.],[15.,16.,74.],.39)]
    wet, penalty = [], []
    for p in range(8):
        theta = p*np.pi/4
        motion = amp*(unit(31*i)*np.sin(theta) + unit(31*i+90)*.32*np.cos(theta)
                      + np.array([0,0,1.15*np.sin(theta-.3)]))
        points = base+center+motion
        depth = chord(points,rays,0,body)
        for pos,radii,delta in inserts:
            depth += delta*chord(points,rays,pos,radii)
        if lung:
            depth += .68*np.minimum(chord(points,rays,center+motion,axes),
                                    chord(points,rays,inserts[1][0],inserts[1][1]))
        length = sum(chord(points,rays,pos,radii) for pos,radii in oars)
        penalty.append(np.minimum(1.,length/46.))
        wet.append(depth)
    wet = np.array(wet)
    penalty = np.array(penalty)
    valid = penalty[0] < 1
    lo = np.array([np.percentile(w[v] if v.any() else w,3) for w,v in zip(wet[0],valid)])
    hi = np.array([np.percentile(w[v] if v.any() else w,97) for w,v in zip(wet[0],valid)])
    # Monoenergetic sweep library with rounded machine ranges.
    band = 8 if not lung else 7
    windows = []
    for s in range(n):
        choices = []
        for shift in range(0,stride-10):
            for size in (7,8,9,10,11):
                start = stride*s+shift
                end = start+size-1
                top = round(hi[start]+band/2)
                bottom = round(lo[end]+band/2)
                if lung:
                    middle = (lo[start]+hi[start]+lo[end]+hi[end])/4 + band/2
                    top = max(top,round(middle+18))
                    bottom = min(bottom,round(middle-18))
                if top-bottom < size*1.5:
                    continue
                ranges = np.rint(np.linspace(top,bottom,size)).astype(int)
                choices.append((start,ranges))
        assert choices
        windows.append(choices)
    # Retain only geometry with unambiguous up-switches for every trim.
    for s in range(n-1):
        ceiling = min(x[1][0] for x in windows[s+1])-9
        keep = [x for x in windows[s] if x[1][-1] <= ceiling]
        if keep:
            windows[s] = keep
        else:
            # An exceptionally steep profile needs a split range envelope.
            mid = (min(x[1][-1] for x in windows[s])+max(x[1][0] for x in windows[s+1]))//2
            windows[s] = [x for x in windows[s] if x[1][-1] <= mid-4]
            windows[s+1] = [x for x in windows[s+1] if x[1][0] >= mid+5]
            assert windows[s] and windows[s+1], (i,s,mid)
    work = rng.integers(0,4,count)
    spots = np.array([61,81,101,121])[work]
    mu = np.array([66,78,90,102])[work]
    uncertainty = (0.025 if brain else .03)
    scenario = np.array([wet,wet*(1-uncertainty)-1.1,wet*(1+uncertainty)+1.1])
    return dict(wet=scenario, obstruction=penalty, windows=windows, pitch=pitch,
                spots=spots, mu=mu, period=period, phase0=.127*(i%5),
                machine=dict(v_max=5.,a_max=acc,a_min=-acc,j_max=jerk),
                window=round(pitch*frac,5), levels=16, up=up, down=.6,
                band=band, goal=float(n*(1.5 if brain else (1.45 if lung else 1.4))), floor=BUDGET[i][0], limits=BUDGET[i][1:])


# Case budgets in order of coverage floor and four losses.
BUDGET = [
    [9.808, 0.6397, 0.05171, 0.4432, 99.04],
    [8.81, 0.641, 0.06097, 0.4404, 113.4],
    [11.46, 0.5289, 0.08053, 0.4124, 120.2],
    [9.378, 1.096, 0.0796, 0.9655, 156],
    [5.333, 1.881, 0.1402, 1.311, 128.7],
    [5.728, 2.949, 0.2022, 2.1, 141],
    [7.925, 1.838, 0.1615, 1.446, 137.5],
    [4.167, 1.701, 0.13, 0.8738, 136.6],
    [5.505, 0.9513, 0.02612, 2.225, 94.41],
    [3.296, 2.821, 0.07169, 1.652, 96.01],
    [4.236, 2.391, 0.04416, 2.327, 98.42],
    [5.856, 0.5977, 0.07395, 2.225, 92.81],
]
