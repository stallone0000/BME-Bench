import numpy as np
from scipy import ndimage as nd
from metrics import integrate

regimes = ['anisotropic','contrast','bias','blur_noise','focal','ghost']
grids = [
 (32,48,52),(48,44,42),(44,46,48),(40,48,46),(46,50,48),(48,44,48),
 (56,40,36),(44,48,50),(42,48,46),(48,46,44),(46,46,48),(50,48,44)]

def make(i):
    rng = np.random.default_rng(83571+137*i)
    shape = grids[i]
    spacing = tuple(map(float,np.array([176,198,180])/shape))
    grid = np.indices(shape,dtype=float)
    # Smooth anatomical changes on scales comparable to a cerebral lobe.
    v = np.zeros_like(grid)
    for k in range(18):
        freq = rng.normal(size=3)
        freq *= rng.uniform(.55,1.55)/np.linalg.norm(freq)
        phase = np.einsum('i,i...->...',freq/shape,grid)*2*np.pi+rng.uniform(0,6.28)
        v += rng.normal(size=(3,1,1,1))*np.cos(phase)
    v *= (.46+.055*(i%3))/v.std()
    v += rng.uniform(-.55,.55,(3,1,1,1))
    r,t = integrate(v),integrate(-v)
    texture = nd.gaussian_filter(rng.normal(size=shape),.95)
    texture /= texture.std()
    phase = rng.uniform(0,6.28,3)
    def scan(coords,second):
        z,y,x = (coords/np.array(shape)[:,None,None,None]-.5)*2.35
        x = x+.025*np.sin(4*y+phase[0])
        z = z+.055*y*y
        rho = np.sqrt((z*1.04)**2+y*y+(x*1.06)**2)
        folds = (np.sin(14*y+phase[1]+3*z)*np.cos(12*x+phase[2])+
                 .65*np.sin(17*z+5*x+phase[0]))
        brain = (rho+.035*folds<1)&~((abs(x)<.033)&(z<-.16))
        white = rho+.11*folds<.78
        deep = ((abs(x)-.245)/.16)**2+(y/.42)**2+(z/.31)**2<1
        csf = ((abs(x)-.135)/.105)**2+((y+.04)/.43)**2+((z+.07)/.21)**2<1
        # Three cortical territories, three white matter territories and two nuclei/CSF regions per side.
        region = 1+(y>-.23).astype(int)+(y>.23)+3*white
        label = np.where(brain,np.where(csf,8,np.where(deep,7,region))+8*(x>0),0)
        tex = nd.map_coordinates(texture,coords,order=3,mode='reflect')
        a = np.where(csf,.24,np.where(deep,.94,np.where(white,1.35,.79)))+.115*tex
        if i%6==1 or i>=9:
            a = 1.91-a
        a *= 1+.065*y+.045*z
        if second:
            a *= 1.13
            if i%6==2:
                a *= 1+.12*x-.09*y
            if i%6==4:
                a += .55*np.exp(-((x-.42)**2+(z-.18)**2+y*y)/.021)
        a = nd.gaussian_filter(a*brain,.68 if second and i%6==3 else .48)
        if second and i%6==5:
            a += .055*np.roll(a,9,axis=1)
        a += rng.normal(0,.026 if i%6==3 else .009,shape)
        return np.clip(a*brain,0,4).astype('f'),label.astype('i')
    f,l = scan(grid,False)
    m,h = scan(grid+t,True)
    return np.stack([f,m]),spacing,(r,t),(l,h)
