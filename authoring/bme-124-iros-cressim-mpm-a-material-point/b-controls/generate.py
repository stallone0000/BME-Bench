import random,subprocess,json,math,pathlib
from math import sin,cos,sqrt
out=pathlib.Path('../../../tasks/bme-124-iros-cressim-mpm-a-material-point/tests')
lo=[1]*4+[.1]*2+[1.18]*2+[.025]*2
hi=[4]*4+[.72]*2+[1.98]*2+[.36]*2
mid=[(x+y)/2 for x,y in zip(lo,hi)]
def line(v):return ' '.join(map(str,v))+'\n'
def program(i,replay):
    g=i//2
    h=[1.2,1.05,1.43,1.1,1.27,1.55][g]
    dt=[.055,.044,.07,.052,.06,.075][g]
    tau=[.4,1.32,.21,.73,.54,1.1][g]
    n=8+i%2
    m=32 if not replay else 15+i
    k=(46+i if not replay else 38+3*i)
    z=line([n**3,m,k,h,dt,tau])
    for j in range(n**3):
        a=[j//n**c%n-(n-1)/2 for c in range(3)]
        x=[h*(7.5+.68*(u+r.uniform(-.18,.18))) for u in a]
        vol=(h*.68)**3
        z+=line(x+[vol*r.uniform(.95,1.09),vol,int(a[2]>=0)*2+int(a[g%2]>=0)])
    z+=line(r.sample(range(n**3),m))
    phi=r.random()*6
    for j in range(k):
        t=j*(.29 if replay else .39)+phi+.0018*j*j
        y=7.5+.73*sin(.37*t)
        radius=3.2+.32*cos(t*.23)
        needle=[7.5-radius+.56*cos(.65*t),y,7.5+.85*sin(t*.51)]
        span=[7.5+.59*sin(.59*t),7.5+(.45 if g==3 else .96)*cos(.54*t),7.5+.66*cos(.71*t)]
        for b,c in enumerate([needle,span]):
            mass=[[31,18],[50,42],[26,38],[15,13],[7,56],[47,9]][g][b]
            f=t*(1+.37*b)
            v=[.155*sin(f)+.075*cos(2.7*f),.17*cos(1.3*f)+.066*sin(2*f),.18*sin(.82*f+.3)]
            w=[.031*sin(1.61*f),.029*cos(.77*f),.036*sin(1.24*f)]
            z+=line([u*h for u in c]+[mass]+[mass*h*h*u for u in ([4,6,5] if not b else [2,3,4])]+v+w)
        z+=line([radius*h,-1.14,1.21])
        angle=(1.2 if replay else .16)+.46*sin(.41*t)
        for u in [-3.4,-1.7,0,1.7,3.4]:
            z+=line([h*(span[0]+u*cos(angle)),h*(span[1]+.21*sin(u+t)),h*(span[2]+u*sin(angle))])
    return z,k,12+3*m
def run(z,p):
    return list(map(float,subprocess.check_output(['./refbench'],input=(z+line(p)).encode()).split()))
for i in range(12):
    r=random.Random(741923+i)
    p=[x+(y-x)*r.uniform(.12,.88) for x,y in zip(lo,hi)]
    if i>=8:p[i-2]=lo[i-2]+(.03 if i%2 else .97)*(hi[i-2]-lo[i-2])
    z,k,d=program(i,False)
    q=run(z,p)
    y=[q[2+j*d:2+(j+1)*d] for j in range(k)]
    scale=[sqrt(sum(a[l]**2 for a in y)/k) for l in range(12)]
    sig=[s*.001 for s in scale]+[.00015]*(d-12)
    drift=[(r.uniform(-.15,.15)*s,r.uniform(-.13,.13)*s) for s in scale]
    fit=z+line(sig)
    for j in range(k):
        row=[]
        for b,delay in enumerate([i%5-2,(3*i+1)%5-2]):
            if not 0<=j-delay<k or (j-7-11*b-i)%k<3:
                row.extend([-999]*6)
                continue
            load=y[j-delay]
            bad=r.random()<(.11+.10*(abs(load[6*b])>scale[6*b]))
            gain=r.uniform(.42,.86) if bad else 1
            for l in range(6*b,6*b+6):
                row.append(gain*load[l]+drift[l][0]+drift[l][1]*j/k+r.gauss(0,sig[l])+bad*r.gauss(0,.17*scale[l]))
        common=[r.gauss(0,.008) for _ in range(3)]
        for l in range(12,d,3):
            if r.random()<.11:
                row.extend([-999]*3)
                continue
            bad=r.random()<.16
            for c in range(3):
                row.append((.57 if bad else 1)*y[j][l+c]+common[c]+r.gauss(0,sig[l])+bad*r.gauss(0,.012))
        fit+=line(row)
    replay,k,d=program(i,True)
    target=run(replay,p)
    nominal=run(replay,mid)
    print(i,q[:2],target[:2],nominal[:2],flush=True)
    assert all(.65<=v<=1.45 for v in target[:2]+nominal[:2])
    (out/f'{i}.json').write_text(json.dumps(dict(fit=fit,replay=replay,k=k,d=d,target=target,nominal=nominal,p=p),separators=(',',':')))
