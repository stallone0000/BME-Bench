import sys
import numpy as np, subprocess,json
from math import sin,cos
def flat(a):return ' '.join(map(str,np.ravel(a)))+'\n'
def noise(y,r):
 global phase
 T=len(y)
 sd=np.r_[[.009]*3,[.032]*3,[.009]*3,[.032]*3,[.00085]*72]*(.8+.12*r)/5
 sd[:12]/=2
 sd[12:]*=2
 phase=g.uniform(.02,.48,(T,1))
 x=((1-phase)*y+phase*np.vstack([np.zeros(84),y[:-1]]))/sd
 z=x+g.normal(size=x.shape)
 delays=[(i*3)%5-2,2-(i*3)%5]
 used=set()
 starts=[]
 for j,d in enumerate(delays):
  options=[k for k in range(4,T-9) if not used.intersection(range(k-d,k+gap[j]-d))]
  start=g.choice(options)
  starts.append(start)
  used.update(range(start-d,start+gap[j]-d))
  used.update(k for k in range(T) if not 0<=k+d<T)
 for j,d in enumerate(delays):
  a=slice(j*6,j*6+6)
  z[:,a]=np.roll(z[:,a],d,axis=0)
  start=starts[j]
  valid=[k for k in range(T) if 0<=k-d<T and k not in range(start,start+gap[j])]
  bad=sorted((np.linalg.norm(x[k-d,a])*g.uniform(.5,1.5),k) for k in valid if k-d not in used)[-9-r:]
  used.update(k-d for _,k in bad)
  for _,k in bad:
   t=k-d
   echo=(.5-phase[t,0])
   other=((1-echo)*y[t,a]+echo*(y[t-1,a] if t else 0))/sd[a]
   z[k,a]+=g.uniform(.98,.998)*other-x[t,a]+g.normal(size=6)*g.uniform(8,16)
  z[:,a]+=g.uniform(-7,7,6)+np.linspace(-1,1,T)[:,None]*g.uniform(-6,6,6)
  z[list(set(range(T))-set(valid)),a]=np.nan
 reg=np.zeros(3)
 for k in range(T):
  reg=.65*reg+g.normal(size=3)*(4+3*(i%3))
  w=z[k,12:].reshape(24,3)
  w+=reg
  for m in g.choice(24,5+i%3,False):
   w[m]+=(g.uniform(.2,.65)-1)*x[k,12+3*m:15+3*m]+g.normal(size=3)*g.uniform(6,21)
  w[g.choice(24,15+(k+i)%5,False)]=np.nan
 return flat(sd)+flat(np.nan_to_num(z*sd,nan=-999))
def program(T,re):
 h=1.22+.08*(i%4)
 dt=.078 if not re else .05+.004*(i%5)
 tau=.24+.054*(i%7)
 xyz=(np.indices((8,8,8)).reshape(3,-1).T-3.5)*.91+7.5+g.uniform(-.15,.15,(512,3))
 reg=(xyz[:,0]>7.5)*2+(xyz[:,2]>7.5)
 marks=[]
 for j in range(4):
  idx=np.where(reg==j)[0]
  marks.extend(g.choice(idx[np.argsort(np.linalg.norm(xyz[idx]-7.5,axis=1))[:50]],6,False))
 a=f'512 24 {T} {h} {dt} {tau}\n'
 for x,j in zip(xyz,reg):
  vol=(.91*h)**3
  a+=flat([*(x*h),vol*g.uniform(.96,1.08),vol]).rstrip()+" "+str(j)+"\n"
 a+=flat(marks)
 for k in range(T):
  u=.17*k+i*.49+re*1.4
  c=np.array([4.6+.53*sin(u),7.5+1.1*cos(u),7.5+.7*sin(.8*u)])
  s=np.array([7.5+cos(u),7.5-sin(u),7.5+.85*cos(1.5*u)])
  for j,cen in enumerate([c,s]):
   w=g.normal(size=3); v=g.normal(size=3)
   v=v/np.linalg.norm(v)*g.uniform(.48,.92)
   w=w/np.linalg.norm(w)*g.uniform(.08,.205)
   if not re:
    v=.54*v+.46*np.array([sin(.41*k+j),cos(.34*k+j),sin(.28*k+2*j)])*.69
   if re:
    v*=repeat.uniform(.50,.54); w*=repeat.uniform(.50,.54)
   a+=flat([*(cen*h),[49,40][j] if not re else 8+i*3+j*4,*(np.array([370,280,430])*(1 if not re else .18+.05*i)),*v,*w])
  a+=flat([h*(3.2+.32*cos(u)),-1.36,1.4])
  theta=.5*sin(u)+re*1.27
  for l in range(-2,3):a+=flat(h*(s+[1.82*l*cos(theta),.45*sin(l+u),1.82*l*sin(theta)+.17*l*l]))
 return a
def sim(a,p):
 return np.fromstring(subprocess.check_output(['ref/bench'],input=(a+flat(p)).encode()),sep=' ')
for i in range(12):
 g=np.random.default_rng(613810+i)
 T=48+4*(i%3);gap=g.integers(3,8,2)
 p=g.uniform([1.22]*4+[.18]*2+[1.32]*2+[.06]*2,[3.84]*4+[.66]*2+[1.88]*2+[.32]*2)
 repeat=np.random.default_rng(int(sys.argv[1])+100+i)
 p+=repeat.uniform(-.012,.012,10)*np.array([3]*4+[.62]*2+[.8]*2+[.335]*2)
 # Re-test the same transfer protocols under independent acquisitions.
 r=program(36+4*i,1)
 # Preload differences for each mechanical family, signs randomized.
 delta=np.array([3]*4+[.62]*2+[.8]*2+[.335]*2)*np.array([.014]*6+[.0035]*4)
 delta*=g.choice([-1.,1.],10)*(.76+.12*(i%5))
 g=np.random.default_rng(int(sys.argv[1])+i)
 gap=g.integers(3,8,2)
 c=program(T,0)
 y=sim(c,p+delta); mid=sim(r,[2.5]*4+[.41]*2+[1.58]*2+[.1925]*2); truth=sim(r,p)
 print(i,y[:2],mid[:2],truth[:2])
 fit=c+noise(y[2:2+84*T].reshape(T,84),i%4)
 json.dump(dict(phase=phase.ravel().tolist(),fit=fit,replay=r,p=p.tolist(),mid=mid.tolist(),truth=truth.tolist()),open('/out/%d.json'%i,'w'))
