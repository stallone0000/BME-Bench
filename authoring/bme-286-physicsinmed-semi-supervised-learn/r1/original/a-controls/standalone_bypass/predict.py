"""Independent supervised log-dose predictor for segmented image batches."""
import numpy as np
import sys

def features(data):
    roi = data['mask'] > 0
    uptake = data['pet']/data['exposure'][:,None,None]-data['floor'][:,None,None]
    volume = data['mask'].sum((2,3))
    uptake = (roi*uptake[:,None]).sum((2,3))/volume
    return np.stack([np.ones_like(volume),np.log(uptake.clip(.01)),np.log(volume)],axis=2)

def predict(training, labels, test):
    x, z = features(training), features(test)
    return np.stack([np.exp(z[:,j] @ np.linalg.lstsq(x[:,j],np.log(labels[:,j]),rcond=None)[0])
                     for j in range(6)],axis=1)

if __name__ == '__main__':
    with np.load(sys.argv[1]) as training, np.load(sys.argv[2]) as test:
        np.save(sys.argv[3],predict(training,training['dose'],test))
