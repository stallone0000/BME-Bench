from phantom import *
exec(open('dataset.py').read().split('# EDIT BELOW')[0]+open('/sol/calibration').read().lstrip(' '))
for i in range(12):
    ex,no,g,v,ref,gt=make(i)
    fit=Calibration(ex,no,g).estimate()
    print(i,np.linalg.norm(fit-ref)/np.linalg.norm(ref),np.round(np.linalg.norm((fit-ref).reshape(6,-1),axis=1)/np.linalg.norm(ref.reshape(6,-1),axis=1),2))
