

def identify(batch):
    # Use the provided centres with a homogeneous regional map.
    theta = numpy.broadcast_to(batch['mean'][:,None,:], (*batch['weight'].shape[:2],4)).copy()
    advance(batch['start'].transpose(2,0,1),theta.transpose(2,0,1),batch['sham'][:,:,0])
    return theta
