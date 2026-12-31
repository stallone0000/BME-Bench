from pathlib import Path
a=Path(__file__).resolve().parent
s=(a.parents[1]/'easy-pool'/(a.name+'__round-1')/'solution/method.py').read_text()
s=s[:s.index('def calibrate')]+(a/'calib.part').read_text()+s[s.index('def repair'):]
s=s.replace('    raw = np.concatenate([y0,(yt-(1-t)*y0)/t],axis=1)','')
i=s.index('    R,d = pose(np.tile')
j=s.index('        x,J = evaluate',i)
s=s[:i]+'''    valid = mask[...,None]
    R,d,edges,M,blocks,H = initialize(ref,y0,yt,valid)
    prob = 0.
    states = np.zeros((n+1,4))
    for it in range(18):
        first = (y0-d)@np.linalg.inv(H)+d
        intermediate = (yt-d-6*M[:,3:])@np.linalg.inv(H@M[:,:3])+d
        obs = np.concatenate([first,(intermediate-(1-t)*first)/t],axis=1)
'''+s[j:]
i=s.index('        if it in (1,4,7,10,13,15)')
j=s.index('        residual =',i)
s=s[:i]+'''        if it in (0,1,3,5,8,11,14,16):
            target = model@R+offset
            obs_t = (yt-d-6*M[:,3:])@np.linalg.inv(M[:,:3])
            measured = np.concatenate([y0-d,(obs_t-(1-t)*(y0-d))/t],axis=1)
            if it in (1,5):
                local = stretch(target,measured,wt)
                blocks = partition(local.reshape(n,-1),.051)
            H = stretch(target,measured,wt,blocks)
            design = (1-t)*(y0-d)+t*(target[:,52:]@H)
            M = relative(design,yt-d,valid,edges,M)
'''+s[j:]
(a/'a-controls/strong_competent_baseline/method.py').write_text(s)
s=s[:s.index('def state_prob')]+(a/'joint.part').read_text()+s[s.index('def partition'):]
i=s.index('        if it in (2,5,9,14)')
j=s.index('        physical -=',i)
s=s[:i]+'''        aligned = (obs-d)@R.transpose(0,2,1)
        cycle_delta = cycle(x)
        if it in (1,4,8,13):
            states = identify(x,cycle_delta,aligned,sd,visible)
        physical = x+response(x,cycle_delta,states,aligned,sd,visible)
'''+s[j:]
s=s.replace('    prob = 0.\n','')
(a.parents[1]/'tasks'/a.name/'solution/method.py').write_text(s)
