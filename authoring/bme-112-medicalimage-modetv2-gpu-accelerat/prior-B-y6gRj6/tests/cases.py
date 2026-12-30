"""Material coordinates lie halfway between two acquisitions."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, spline_filter

# regime, count, crop, pitch, translation, nonlinear amplitude, noise SD
DESIGN = [
 ('brain-oblique',2,(40,44,48),(1.1,1.,1.2),(1.4,-1.2,.7),.22,.004),
 ('abdomen-breath',2,(36,48,44),(1.6,1.,.9),(-1.7,.6,1.),.31,.005),
 ('brain-gamma',2,(44,40,40),(.9,1.2,1.),(.7,1.6,-1.),.23,.006),
 ('abdomen-streak',2,(40,52,48),(1.3,.9,1.),(1.4,-.8,-1.4),.32,.006),
 ('brain-bias',2,(48,48,44),(1.,.8,1.1),(-.8,-1.4,1.3),.33,.005),
 ('abdomen-lesion',2,(44,44,56),(1.4,1.,.95),(1.75,.9,-.6),.34,.007),
 ('brain-slab',1,(16,48,44),(2.2,.9,.95),(.45,-1.,.8),.11,.003),
 ('abdomen-grain',1,(40,48,52),(1.3,1.,1.),(-1.35,1.,-.9),.24,.013),
 ('brain-shear',1,(56,52,48),(.9,1.,1.),(1.6,-1.65,1.),.39,.005),
 ('abdomen-small',1,(32,40,36),(1.2,1.,1.1),(.19,-.27,.32),.19,.005),
]
PLAN = [(row[0],i) for row in DESIGN for i in range(row[1])]

def make(index):
    name, rep = PLAN[index]
    _,_,shape,pitch,shift,amp,noise = next(r for r in DESIGN if r[0]==name)
    rng = np.random.default_rng(783291+index)
    n = np.array(shape)[:,None,None,None]
    grid = np.indices(shape,dtype=float)
    z,y,x = r = (grid+.5)*2/n-1
    def texture(width):
        a = gaussian_filter(rng.normal(size=shape),width)
        return a/a.std()
    grain = texture(1.05)
    rough = .035*texture(2)
    labels = np.zeros(shape,int)
    def organ(k,c,radius):
        inside = sum(((a-b)/s)**2 for a,b,s in zip(r,c,radius)) + rough < 1
        labels[inside] = k
    if name.startswith('brain'):
        organ(1,(0,0,0),(.89,.9,.81))
        labels[(labels==1)&((z/.75)**2+(y/.76)**2+(x/.66)**2+.12*grain<1)] = 2
        for side in [-1,1]:
            organ(3,(.06,-.02,.13*side),(.17,.34,.085))
            organ(4,(-.27,.14,.31*side),(.16,.22,.12))
        levels = [.04,.55,.73,.19,.43]
    else:
        organ(1,(0,0,0),(.93,.79,.94))
        organ(2,(.16,-.14,-.32),(.52,.43,.47))
        organ(3,(0,.43,0),(.72,.13,.14))
        for side in [-1,1]:
            organ(4,(-.2,.21,.46*side),(.29,.185,.16))
        organ(5,(0,.11,.04),(.68,.09,.085))
        if name.endswith('lesion'):
            organ(6,(.22,-.19,-.3),(.15,.12,.12))
        levels = [.035,.37,.56,.88,.47,.73,.26]
    base = gaussian_filter(np.take(levels,labels),.86)
    material = spline_filter(base + (.008+.055*(labels>0))*grain + .018*texture(2.8))
    # For material point m the observed positions are m +/- delta(m)/2.
    # Solve both inverse maps by contraction, with a residual check.
    phase = rng.uniform(-1,1,3)
    def delta(m):
        a,b,c = (m+.5)*2/n-1
        wave = np.array([np.sin(2*b+phase[0])*np.cos(1.7*c),
                         np.sin(2*c+phase[1])*np.cos(1.8*a),
                         np.sin(2*a+phase[2])*np.cos(1.6*b)])
        shear = np.array([c-.5*b,a+.4*c,-b+.3*a])
        return (-1)**rep*(np.array(shift)[:,None,None,None]+amp*(wave+1.3*shear+.55*np.sin(2*np.array([a,-b,c]))))
    images, targets, compartments = [],[],[]
    for sign in (1,-1):
        m = grid
        for _ in range(10):
            m = grid+sign*.5*delta(m)
        t = sign*delta(m)
        assert np.max(abs(m-grid-.5*t)) < 1e-9
        targets.append(t)
        compartments.append(map_coordinates(labels,m,order=0,mode='nearest'))
        a = map_coordinates(material,m,order=3,mode='mirror',prefilter=False).clip(0,1)
        gamma = .22 if name.endswith('gamma') else .055
        a = .04+.022*sign+(.88-.065*sign)*a**(1+sign*gamma)
        if name.endswith('bias'):
            a *= 1+sign*.064*(x+y*z)
        if name.endswith('streak'):
            a += .026*np.sin(48*(x+.35*y))*np.exp(-12*(x+.35*y)**2)*sign
        images.append((a+rng.normal(0,noise,shape)).clip(0,1))
    return np.array(images,np.float32)[:,None],pitch,np.array(targets),np.array(compartments)
