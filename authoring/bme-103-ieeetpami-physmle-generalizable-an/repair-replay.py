from bench import packet,C
import camera
for name,i,c in [('ramp',0,1500),('slow_breath',1,840),('illumination',3,720),('illumination',4,540)]:
    args,(_,beats,h)=packet(name,i)
    _,b,hr,_,_=camera.run(*args)
    j=list(C).index(c)
    print(name,i,c,len(beats),len(b),h[0,j],hr[j],max(abs(hr-h[0])))
    assert len(beats)==len(b)
