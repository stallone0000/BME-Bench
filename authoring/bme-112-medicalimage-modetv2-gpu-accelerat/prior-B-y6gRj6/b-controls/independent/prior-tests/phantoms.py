"""Material coordinates are in the first acquisition's lattice."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

# acquisition, D H W, pitch, displacement scale, noise
plans = [
 ('cortical_twist',(36,40,44),(1,1,1),1.05,.006),
 ('cortical_twist',(40,48,40),(1.1,1,.9),1.25,.008),
 ('ventricular_dilation',(32,40,40),(1.2,.9,1),.92,.006),
 ('ventricular_dilation',(40,36,44),(.9,1.1,1),1.12,.009),
 ('mr_bias',(36,44,40),(1,1.2,1),1.15,.008),
 ('mr_bias',(40,40,36),(1.2,1,.9),.96,.007),
 ('mr_thick_slice',(24,44,48),(2.2,.8,.9),.87,.005),
 ('mr_ghost',(32,40,36),(1.25,1,1),.96,.012),
 ('liver_excursion',(40,44,48),(1.1,1,.95),1.4,.005),
 ('liver_excursion',(36,40,52),(1.25,.9,.85),1.18,.006),
 ('renal_shear',(36,44,48),(1.2,1,1),1.15,.008),
 ('renal_shear',(32,40,44),(1.3,.95,.9),1.02,.007),
 ('ct_streak',(40,40,48),(1,.9,1),1,.011),
 ('ct_streak',(36,44,44),(1.1,1,.9),1.1,.009),
 ('ct_short_crop',(16,40,48),(1.5,1,.9),.75,.006),
 ('ct_lesion',(44,48,56),(1.1,1,.8),1.23,.008)
]

def generate(i):
    family,shape,pitch,scale,noise = plans[i]
    random = np.random.default_rng(79141+937*i)
    grid = np.indices(shape,dtype=float)
    radius = (np.array(shape)[:,None,None,None]-1)/2
    z,y,x = (grid-radius)/radius
    def ball(a,b,c,d,e,f):
        return ((z-a)/d)**2+((y-b)/e)**2+((x-c)/f)**2
    def texture(s):
        t = gaussian_filter(random.normal(size=shape),s)
        return t/t.std()
    rough = texture(1.7)
    labels = np.zeros(shape,'i')
    if i<8:
        r = ball(0,0,0,.86,.86,.89)+.035*rough
        labels[r<1]=1
        labels[r<.64+.065*rough]=2
        for side in (-1,1):
            labels[ball(.04,-.02,.16*side,.23,.32,.085)<1]=3
            labels[ball(-.16,.1,.36*side,.19,.20,.13)<1]=4
        labels[ball(-.52,.3,0,.23,.29,.36)<1]=5
        levels=[.025,.45,.69,.19,.53,.58]
    else:
        r=ball(0,0,0,1.28,.86,.92)+.022*rough
        labels[r<1]=1
        labels[r<.77]=2
        labels[ball(.2,-.2,-.25,.54,.37,.49)<1]=3
        labels[ball(.13,-.1,.47,.42,.29,.18)<1]=4
        for side in (-1,1):
            labels[ball(-.2,.19,.39*side,.31,.17,.14)<1]=5
        labels[((x-.035*np.sin(3*z))/.11)**2+((y-.36)/.14)**2<1]=6
        if family=='ct_lesion':
            labels[ball(.25,-.22,-.28,.18,.16,.13)<1]=7
        levels=[.04,.27,.46,.62,.52,.68,.91,.34]
    material=np.take(levels,labels)+(.048*texture(.92)+.026*rough)*(labels>0)
    material=gaussian_filter(material,.78)
    shift=random.uniform(.33,.76,3)*random.choice([-1,1],3)
    phase=random.uniform(-1,1,3)
    def motion(p):
        a,b,c=(p-radius)/radius
        v=np.array([np.sin(2*b+phase[0])*np.cos(1.6*c),
                    np.sin(2*c+phase[1])*np.cos(1.8*a),
                    np.sin(2*a+phase[2])*np.cos(1.7*b)])*.38
        if family=='cortical_twist':
            v[1]+=c*.52
            v[2]-=b*.52
        elif family=='ventricular_dilation':
            v+=1.45*np.exp(-3*(a*a+b*b+c*c))*np.array([a,b,c])
        elif family=='liver_excursion':
            v[0]+=np.sign(shift[0])*.72*np.exp(-2*(b*b+c*c))
        elif family=='renal_shear':
            v[0]+=.53*np.tanh(3*c)
        return scale*(v+shift[:,None,None,None])
    forward=motion(grid)
    reverse=-forward
    for _ in range(12):
        reverse=-motion(grid+reverse)
    assert np.abs(reverse+motion(grid+reverse)).max()<1e-7
    coords=grid+reverse
    moving=map_coordinates(material,coords,order=3,mode='nearest')
    other=map_coordinates(labels,coords,order=0,mode='nearest')
    # Independent scanner window and display response between acquisitions.
    scanner = np.random.default_rng(2197 + i)
    gamma = scanner.uniform(.82, 1.18)
    gain = scanner.uniform(.76, .98)
    black = scanner.uniform(.015, .09)
    moving = black + gain * moving.clip(0)**gamma
    if family=='mr_bias':
        moving*=1+.059*x-.04*z
    if family=='mr_ghost':
        moving+=.047*np.roll(moving,9,axis=1)
    if family=='ct_streak':
        moving+=.026*np.sin(31*x+22*y)*np.exp(-22*(x+y*.7)**2)
    pair=np.stack([material,moving])[:,None]
    pair+=random.normal(0,noise,pair.shape)
    return pair.clip(0,1).astype('f'),np.stack([forward,reverse]),np.stack([labels,other])
