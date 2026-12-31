from probe import *
for j in [14]:
    cfg,Q,k,shot,sigma=generate_exam(j,0)
    np.savez('/cache/%d'%j,Q=Q.astype('f'),a=recover(k,shot,sigma).numpy())
