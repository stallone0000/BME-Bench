exec(open('/r/init.py').read().split(' s=refine')[0].replace('[9,6]','[9]')+"""
 for u in [.8,1.,1.15,1.32,1.6]:
    for n in [3,8]:
        s=refine(wave,c['probes'],np.full(6,u),[12]*n+[5,4,3,2.5,2,1.5,1.2,1,.85,.7,.6,.55])
        r=c['picks'][:,1:]-wave.obs(s,c['probes'])[:,:,None]
        print(u,n,s**-2,find_focus(wave,s),match(r,.55,np.clip(.5+r.mean()/22,.16,.84),'score'))
""")
