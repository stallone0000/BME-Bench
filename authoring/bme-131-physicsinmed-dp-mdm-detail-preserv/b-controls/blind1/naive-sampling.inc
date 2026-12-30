from scipy.ndimage import gaussian_filter
class Prior:
    def __init__(self,view): pass
    def estimate(self,image,k,band,sigma,*args):
        return gaussian_filter(image,.35+sigma*5)
