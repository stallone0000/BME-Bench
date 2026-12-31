"""Optional helper for recover(path). Input and output are MAT v5 files."""
import sys
from scipy.io import loadmat, savemat

def estimate(a):
    raise NotImplementedError

if __name__ == '__main__':
    savemat(sys.argv[2], {'U': estimate(loadmat(sys.argv[1]))})
