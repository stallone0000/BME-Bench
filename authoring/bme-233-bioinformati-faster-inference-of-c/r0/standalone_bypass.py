
def standalone(ns,epochs,r,probes):
    aux=lift_cm_aux(OrderedDict(A=ns[0]+1,B=ns[1]+1),[('A','B'),('B','A')])
    x,f=lift_cm(aux,epochs)
    return *pack(x,f,ns,r),f,x.transpose(0,2,1)@probes,f@probes

if __name__=='__main__':
    example=standalone((4,4),np.array([[100.,5000.,5000.,5000.,5000.,1e-5,1e-5,1e-5,1e-5]]),4,np.eye(23,2))
    assert example[-1].shape==(5,2) and all(np.isfinite(x).all() for x in example)
    print('Independent entry point computed all eight outputs')
