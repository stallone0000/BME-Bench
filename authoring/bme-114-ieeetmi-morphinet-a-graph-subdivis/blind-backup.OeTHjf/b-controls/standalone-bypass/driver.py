import numpy as np
def run(data):
    field = np.unwrap(data['phase'],axis=0,period=1)*data['period']@data['basis']
    return field, np.broadcast_to(field.mean(1,keepdims=True),(7,len(data['xyz']),3))
