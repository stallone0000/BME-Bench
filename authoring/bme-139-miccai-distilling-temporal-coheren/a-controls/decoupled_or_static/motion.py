
def register(images):
    y,x = np.indices(images.shape[1:])
    X = np.stack([np.ones_like(x),x,y]).reshape(3,-1)
    pinv = np.linalg.pinv(X)
    fields = [-compute_farneback_flow(b,a).reshape(2,-1)@pinv@X
              for a,b in zip(images,images[1:])]
    return np.asarray(fields,dtype='f').reshape(-1,2,*x.shape)
