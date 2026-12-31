"""All lengths in micrometres, times in seconds. Device transport is simulated."""
import numpy as np
from axis import RobotController

DT = .115
X = np.arange(160)[None, :] * 8.
Y = np.arange(-2, 3)[:, None] * 25.
# nominal thickness, puncture travel, footprint, relaxation, motion,
# shadow overhang, false patch strength, distal dropout, layer noise
REGIMES = [
    (350,  88, 158, .63, 14, 42, 48, .24,  7),
    (310,  72, 103, .51, 19, 30, 73, .31,  8),
    (402, 121, 145, .69, 11, 63, 53, .37,  7),
    (445, 137, 116, .56, 12, 48, 89, .27,  9),
    (330,  92, 186, .74, 23, 71, 47, .33,  8),
    (375, 113, 132, .47, 15, 33, 64, .46, 10),
    (430,  97, 169, .79, 20, 68, 76, .28,  6),
    (362, 102, 105, .60, 17, 56, 58, .38,  9),
    (322,  82, 129, .72, 13, 47, 97, .43,  7),
    (390, 116, 200, .53, 26, 50, 69, .35,  8),
    (415, 124, 154, .64, 18, 77, 92, .40, 10),
    (348,  83, 112, .68, 21, 57, 81, .47,  8)]

class Phantom:
    def __init__(self, seed, group, case):
        self.rng = g = np.random.default_rng([seed, group, case])
        h, puncture, width, self.tau, self.motion, self.shadow, self.bias, self.drop, self.noise = REGIMES[group]
        self.robot = RobotController()
        self.p = (.4, .6)[case%2]
        self.vmax = (300., 400.)[case//2%2]
        self.x = g.uniform(355, 435)
        self.z = g.uniform(365, 425)
        self.base = self.z + g.uniform(62, 103)
        self.thickness = h + g.uniform(-18, 18)
        self.slope = g.uniform(-.105, .105)
        self.ytilt = g.uniform(-.1, .1)
        self.phase, self.wave = g.uniform(0, 2*np.pi, 2)
        self.freq = g.uniform(.14, .28)
        self.width = width * g.uniform(.90, 1.1)
        self.puncture = puncture * g.uniform(.90, 1.1)
        self.drag = g.uniform(.25, .52)
        self.residual = g.uniform(.11, .32)
        self.k = 0
        self.travel = self.pending = self.deform = self.deep = 0.
        self.penetrated = False
        self.initial = self.target() - self.z

    def anatomy(self, dx, y):
        x = self.x + dx - 600
        bulk = self.motion*np.sin(self.phase+self.k*self.freq) + 4*np.sin(.53*self.k+self.wave)
        ilm = self.base + bulk + self.slope*x + self.ytilt*y + 11*np.sin(x/173+self.wave)
        thick = self.thickness + 15*np.cos(x/218+self.phase)
        d2 = (dx*dx + y*y)/self.width**2
        return (ilm + self.deform*np.exp(-.5*d2),
                ilm + thick + self.deep*np.exp(-.27*d2))

    def target(self):
        i,r = self.anatomy(0.,0.)
        return i+self.p*(r-i)

    def advance(self, speed):
        self.robot.move_along_needle_axis(self.pending)
        vx, _, vz = self.robot.velocity
        self.travel += self.pending*DT
        self.x += vx*DT
        self.z += vz*DT
        self.k += 1
        self.pending = speed
        free = self.anatomy(0.,0.)[0] - self.deform
        load = max(0., self.z-free)
        if load >= self.puncture:
            self.penetrated = True
        if self.penetrated:
            # relaxation toward residual tenting plus velocity-dependent drag
            eq = self.residual*self.puncture + .95*vz*DT
            self.deform += (eq-self.deform)*(1-self.tau)
        else:
            self.deform = load
        self.deep += .24*(self.drag*self.deform-self.deep)
        return self.anatomy(0.,0.)[1]-self.z

    def scan(self):
        g = self.rng
        vol = np.zeros((5,224,160), dtype=np.uint8)
        dx = X-self.x
        reach = self.shadow*g.uniform(.60,1.25)
        burst = g.random() < self.drop and self.k > 0
        for label, field in enumerate(self.anatomy(dx,Y),2):
            blind = (abs(Y)<50) & (dx<reach) & (dx>-560)
            blind |= (abs(Y)==50) & (abs(dx)<reach*.77) & (g.random((5,1)) < .30)
            visible = (~blind) & (g.random(field.shape)>.16)
            measured = field + g.normal(0,self.noise,field.shape) + g.normal(0,3,(5,1)) + g.normal(0,2.3)
            # Mistaken local interface, shared across neighbouring scans
            for _ in range(2):
                patch = (abs(dx-g.uniform(-170,185))<g.uniform(14,55)) & (abs(Y-g.choice(Y[:,0]))<=25)
                measured[patch] += g.choice([-1,1])*self.bias
            bad = g.random(field.shape)<.043
            measured[bad] += g.uniform(-140,140,bad.sum())
            rows,cols = np.nonzero(visible)
            z = np.rint(measured[rows,cols]/6).astype(int).clip(1,223)
            vol[rows,z,cols] = label

        # Top traces of a bevel with peripheral setbacks. Contiguous losses and ghosts.
        common = g.normal(0, 2.8)
        for row in (1,2,3):
            side = abs(row-2)
            loss = g.uniform(12,70) if (burst or g.random()<self.drop*.5) else 0
            end = self.x-10*side-loss
            cols = np.arange(max(0,int(np.rint(end/8))+1)).clip(0,159)
            depth = self.z + 8*cols-self.x+12*side + common + g.normal(0,4,len(cols))
            ok = (depth>12)&(g.random(len(cols))>.085)
            vol[row,np.rint(depth[ok]/6).astype(int).clip(1,223),cols[ok]] = 1
        for _ in range(3):
            row = g.integers(1,4)
            start = int(self.x/8) + g.integers(-20,14)
            cols = np.arange(start, start+g.integers(2,12)).clip(0,159)
            depth = self.z+8*cols-self.x+g.uniform(-95,95)+g.normal(0,6,len(cols))
            vol[row,np.rint(depth/6).astype(int).clip(1,223),cols] = 1
        vol[g.integers(0,5,14),g.integers(1,220,14),g.integers(0,160,14)] = 1
        return vol
