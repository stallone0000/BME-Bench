import numpy as np
import cv2

def locate(bmode):
    peak = np.argmax(cv2.GaussianBlur(bmode,(5,5),1))
    return np.array([peak % bmode.shape[1],peak // bmode.shape[1]])*.35

if __name__ == '__main__':
    import sys
    for image in np.load(sys.argv[1]):
        print(*locate(image))
