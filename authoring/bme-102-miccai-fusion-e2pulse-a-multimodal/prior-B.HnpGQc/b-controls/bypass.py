import numpy as np
def predict(record):
    facial=record['r_value']@np.linalg.pinv(record['r_basis'])[0]
    return np.interp(np.arange(960),2*np.arange(480),facial)
if __name__=='__main__':
    import sys
    np.save('prediction.npy',predict(np.load(sys.argv[1])))
