from pathlib import Path
s=Path('pilot.py').read_text()
i=s.index('        C = (A[:,82:')
j=s.index('        step = .78',i)
k=s.index('        # Map local')
s=s[:i]+'''        if coupled:
'''+''.join('    '+l+'\n' for l in s[i:j].splitlines())+'''        else:
            u = (B.transpose(0,2,1)@x[ii,missing,None]).reshape(19,4,m,1).sum(1,dtype='d')
            u = np.pad(u,((0,0),(0,8),(0,0)))
            delta,normal = np.linalg.solve(H,np.concatenate((g,u),axis=2)).transpose(2,0,1)
            if cutoff <= .001:
                err = (np.square(x.reshape(19,800).astype('d')).sum(1)-800)*.5
                dot = lambda v: (u[...,0]*v).sum(1)
                delta += normal*((err-dot(delta))/dot(normal))[:,None]
'''+s[j:]
s=s.replace("        projection = np.empty((n,200,98),dtype='f')","""        coupled = cutoff <= .0004
        width = 98 if coupled else 82
        projection = np.empty((n,200,width),dtype='f')""").replace('        link =','        if coupled:\n            link =').replace('        projection[:,:,82:] =','        if coupled:\n            projection[:,:,82:] =').replace('n,98,98','n,width,width').replace('n,98','n,width').replace('packet.p,98','packet.p,width').replace('n,-1,98','n,-1,width')
Path('early_solver.py').write_text(s)
