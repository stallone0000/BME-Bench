from pathlib import Path
a=Path(__file__).resolve().parents[1]
root=a.parents[1]
p=root/'tasks'/a.name/'solution/solve.sh'
s=(root/'easy-pool'/(a.name+'__round-1')/'solution/solve.sh').read_text()
s=s.replace('radius, dx,dy;', 'radius, dx,dy, scale,roll;')
s=s[:s.index('        for(int i=0;')] + '''        double center=(H-1)*.5;
        double m=1+shift[4*f+2]/12, n=shift[4*f+3]/12;
        double invm=1/(12*(m*m+n*n));
        double cx=center+shift[4*f],cy=center+shift[4*f+1];
        for(int i=0;i<N;++i,geometry+=8) {
            double r=radius[branch[i]], u0=geometry[0]-center,v0=geometry[1]-center;
            double x=cx+m*u0-n*v0, y=cy+n*u0+m*v0;
            auto push=[&](double A,double B,double C,double &a,double &b,double &c) {
                a=m*m*A-2*m*n*B+n*n*C;
                b=m*n*(A-C)+(m*m-n*n)*B;
                c=n*n*A+2*m*n*B+m*m*C;
            };
            double a,b,c,ar,br,cr;
            push(geometry[2]-.3,geometry[3],geometry[4]-.3,a,b,c);
            push(geometry[5],geometry[6],geometry[7],ar,br,cr);
            a+=.3+r*r*ar; b+=r*r*br; c+=.3+r*r*cr;
            double id=1/(a*c-b*b);
''' +s[s.index('            double sx='):]
s=s.replace('gx*gx*geometry[5]+2*gx*gy*geometry[6]+gy*gy*geometry[7]', 'gx*gx*ar+2*gx*gy*br+gy*gy*cr')
s=s.replace('                cache.push_back({i,j,w*inv,ratio*dw,ratio*gx,ratio*gy});','''                // dM M^-1 acts on center and covariance, except for the
                // fixed detector variance. Project onto dilation and spin.
                double dil=gx*(u-cx)+gy*(v-cy)-.3*(gx*gx+gy*gy);
                double spin=gy*(u-cx)-gx*(v-cy);
                cache.push_back({i,j,w*inv,ratio*dw,ratio*gx,ratio*gy,
                    ratio*invm*(m*dil-n*spin),ratio*invm*(n*dil+m*spin)});''')
s=s.replace('        const double lag=response[2*f], trail=response[2*f+1];\n','')
s=s.replace('            int z=f*M+j;', '''            int bank=(j/H)%2, idx=4*f+2*bank, dir=bank ? -1 : 1;
            int room=bank ? H-1-j%H : j%H;
            const double lag=response[idx],trail=response[idx+1];
            int z=f*M+j;''')
s=s.replace('j%H>=','room>=')
for i in '123':
    s=s.replace('j-'+i+']','j-'+i+'*dir]')
s=s.replace('dc[2*f+1]', 'dc[idx+1]').replace('dc[2*f]', 'dc[idx]')
s=s.replace('ds[2*f]+=l*p.dx; ds[2*f+1]+=l*p.dy;', '''ds[4*f]+=l*p.dx; ds[4*f+1]+=l*p.dy;
            ds[4*f+2]+=l*p.scale; ds[4*f+3]+=l*p.roll;''')
s=s[:s.index('        C = F')] + '''        size = [N*K,B,4*F,F*G*G,4*F]
        scale = np.repeat([1.,.93,.72,.45,.6],size)
        peak = np.quantile(image,.985,axis=(1,2))
        scale[N*K+B:N*K+B+4*F] = np.repeat(np.clip(.30/np.maximum(peak,.06),.58,3.7),4)
        init = np.repeat([.09,1.,0.,0.,.22],size) / scale
        upper = np.repeat([.8,1.4,2.,.24,.46],size)
        upper[N*K+B:N*K+B+4*F] = np.tile([2.,2.,.90,1.44],F)
        lower = -upper.copy()
        lower[:N*K]=0.
        lower[N*K:N*K+B]=.6
        lower[-4*F:]=.02
        lo,hi=lower/scale,upper/scale
        def unpack(x):
            p,r,s,b,c = np.split(x*scale,np.cumsum(size)[:-1])
            return p.reshape(N,K),r,s.reshape(F,4),b.reshape(F,G,G),c.reshape(F,4)

''' +s[s.index('        def ptr(x):'):]
s=s.replace('np.repeat(c,F//C,axis=0)','c').replace('            dc = dc.reshape(C,-1,2).sum(axis=1)\n','')
s=s.replace('[.039,.038]', '[.031,.03]*2').replace('            val += diff(p.T','''            # Flex is usually smooth, while a slip can change both terms.
            h = np.diff(s[:,2:],axis=0)
            root = np.hypot(h,.12)
            val += .028*root.sum()
            ds[1:,2:] += .028*h/root
            ds[:-1,2:] -= .028*h/root
            val += diff(p.T''')
s=s.replace('(.15,18),(.051,36),(.032,24),(.024,21)','(.15,23),(.051,42),(.032,28),(.024,25)').replace('np.clip(s,-2.', 'np.clip(s[:,:2],-2.')
p.write_text(s)
