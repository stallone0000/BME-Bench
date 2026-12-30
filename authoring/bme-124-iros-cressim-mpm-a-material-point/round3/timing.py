from pathlib import Path
import sys
t=Path(sys.argv[1])
s=Path('panel.py').read_text().replace(' T=len(y)',' global phase\n T=len(y)').replace(' phase=g.uniform',' sd[:12]/=2\n sd[12:]*=2\n phase=g.uniform').replace(' for j,d in enumerate',' used=set()\n for j,d in enumerate').replace('  start=g.integers(4,T-9)','''  options=[k for k in range(4,T-9) if not used.intersection(range(k-d,k+gap[j]-d))]
  start=g.choice(options)
  used.update(range(start-d,start+gap[j]-d))''').replace('  bad=sorted','  bad=sorted').replace('for k in valid)[-9-r:]','for k in valid if k-d not in used and not reserved[j][k-d])[-9-r:]\n  used.update(k-d for _,k in bad)')
# sample disjoint gaps first
s=s[:s.index(' used=set()')] + ''' delays=[(i*3)%5-2,(i+2)%5-2]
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
''' + s[s.index('  valid='):]
s=s.replace(' and not reserved[j][k-d]','').replace('fit=fit,replay','phase=phase.ravel().tolist(),fit=fit,replay').replace('choice(24,14+(k+i)%6','choice(24,15+(k+i)%5')
# Opposite signed delays or one zero to guarantee coverage.
s=s.replace('[(i*3)%5-2,(i+2)%5-2]', '[(i*3)%5-2,2-(i*3)%5]')
Path('generate.py').write_text(s)
e=t/'environment'
(e/'api.h').write_text(Path('api.h').read_text().replace('struct Record {','struct Record {\n    mutable std::vector<double> phase;'))
(e/'driver.cpp').write_text(Path('driver.cpp').read_text().replace('        for(auto v:identify(data)) std::cout<<v<<" ";','''        data.phase.assign(data.samples.size(),.25);
        for(auto v:identify(data)) std::cout<<v<<" ";
        for(auto v:data.phase) std::cout<<v<<" ";'''))
p=e/'smoke.sh'
p.write_text(p.read_text().replace('15,10)', '15,11)'))
p=Path('../a-controls/adapted.cpp')
p.write_text(p.read_text().replace('  expose(y);','  r.phase.assign(phase.data(),phase.data()+n);\n  expose(y);'))
