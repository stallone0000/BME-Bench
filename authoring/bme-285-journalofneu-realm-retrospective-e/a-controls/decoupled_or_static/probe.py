class Readout:
    def __init__(self, calibration, velocity, batch):
        x = calibration.reshape(-1,96)
        self.w = np.linalg.solve(x.T@x+10*np.eye(96),x.T@velocity.reshape(-1,2))
    def step(self, restored, embedding):
        return (restored@self.w).clip(-5,5)
