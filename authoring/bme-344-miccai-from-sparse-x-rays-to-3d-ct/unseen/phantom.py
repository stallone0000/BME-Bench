import numpy as np
from scipy.ndimage import gaussian_filter

Z,Y,X = np.mgrid[-11.5:12,-11.5:12,-11.5:12].astype('f')

def anatomy(r, phenotype=0, stratum=None):
    u=r.uniform
    z=Z-u(-.65,.65)
    x=X-u(-.48,.48)-u(-.055,.055)*z
    y=Y-u(-.45,.45)-u(-.06,.06)*x
    rx=u(9.75,10.65)*(1-.16*(z/10)**2)
    ry=u(7.45,8.3)*(1-.12*(z/10)**2)
    rho=((x/rx)**2+(y/ry)**2)**.5
    body=rho<1
    v=body.astype('f')*u(.98,1.055)
    v[rho>.89]*=.92
    def ell(a,b,c,i,j,k):
        return ((x-a)/i)**2+((y-b)/j)**2+((z-c)/k)**2<1
    lungs=np.zeros_like(body)
    for sign in (-1,1):
        l=ell(sign*(3.96+.06*z),u(-.28,.45),u(-1.1,.1),u(3.12,3.65),u(4.65,5.2),u(8.1,9.7))
        l &= body
        v[l]=u(.15,.32)
        lungs|=l
    v[ell(1.1,-2.2,2.6,3.4,2.9,4.35)]=1.055
    v[(x-.88)**2+(y-1.68)**2<.94]=1.06
    v[(x**2+(y+0.24)**2<.73)&(z<-.4)]=.04
    for s in [-1,1]:
        for b in [-1,1]:
            v[(((x-s*(1.2+.34*(z+3)))**2 + (y-b*.34*(z+3))**2)<.58)&(z>-3)&(z<5)]=1.04
    bone=((x-u(-.25,.25))**2+(y-ry*.69)**2<1.54)
    bone|=(abs(rho-.84)<.048)&(np.cos(z*u(2.1,2.55)+.22*y+u(-3,3))>.26)&(abs(z)<9.5)
    v[bone]=1.42+.37*(u() if stratum is None else (stratum+u())/6)
    opacity=np.zeros_like(body)
    for i in range(2+phenotype%3):
        s=r.choice([-1,1])
        mask=ell(s*u(3.4,5.4),u(-2,2),u(-5,4),u(.95,1.9),u(1,2.3),u(1.25,2.4))&lungs&(v<.5)
        opacity|=mask
        v[mask]=u(.59,1.)
    v+=r.normal(0,.038,v.shape)*body
    return gaussian_filter(v,.49,mode='nearest').clip(0,2),lungs,bone,opacity
