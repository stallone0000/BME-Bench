"""Template-compensated leading reflector and directional shaft support."""
import numpy as np
import cv2


class TransHead:
    def __init__(self, initial):
        self.initial = initial
        self.history = []
        self.ridges = []

    def forward(self, search, template):
        b,h,w = search.shape
        # Rectified tiles carry gain and local echogenicity.
        x = np.pad(search,((0,0),(8,8),(0,0)),mode="reflect").reshape(-1,w)
        z = cv2.resize(np.pad(template,((0,0),(2,2),(0,0)),mode="reflect").reshape(-1,w//4),(w,b*(h+16)))
        scale = np.clip(x.reshape(b,-1).mean(1)/.32,.78,1.45)
        x = x / np.repeat(scale,h+16)[:,None]
        z = z / np.repeat(scale,h+16)[:,None]
        blob = cv2.GaussianBlur(x,(5,5),.96,sigmaY=.75)
        base = cv2.GaussianBlur(x,(13,11),3.,sigmaY=2.6)
        tip = blob-.63*base-.24*z-.13*.32
        if self.history:
            floor = np.minimum.reduce(self.history)
            novelty = np.minimum(blob-floor,.32)
            tip = .49*tip+.51*novelty
        self.history = self.history[-6:]+[blob]
        ridge = cv2.GaussianBlur(x,(3,5),.8)-cv2.GaussianBlur(x,(3,13),.8,sigmaY=2.9)
        self.ridges = self.ridges[-9:]+[ridge]
        ridge = ridge-.58*np.mean(self.ridges,axis=0)
        line = cv2.boxFilter(np.minimum(ridge,.11),-1,(14,1),anchor=(13,0))
        shaft = .78*np.roll(line,4,axis=1)+.22*np.roll(line,14,axis=1)-.68*np.roll(line,-16,axis=1)
        return tip.reshape(b,h+16,w)[:,8:-8],shaft.reshape(b,h+16,w)[:,8:-8]
