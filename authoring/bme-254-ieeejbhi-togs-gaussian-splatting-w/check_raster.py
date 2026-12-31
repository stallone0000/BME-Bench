import dense,phantom,numpy as np
for i in range(12):
    scan,target=dense.make(i,1998+i)
    cam,t=scan['camera'],scan['time']
    diff=[]
    for d in (target[2][:,None],0.):
        args=(scan,target,cam,t,d)
        diff.append(abs(dense.render(*args)-phantom.render(*args)).max())
    print(i,*diff)
    assert max(diff)<2.e-14
