    def advance(self, frame, body, drive):
        from .runtime import RATE
        f = frame
        # Weighted damped inverse of the loaded tip Jacobian with measured feedback.
        q = f.encoder[None] + np.eye(9)*.001
        J = ((self.robot.shape(q*.001)[:,-1]*1000-body[-1])/.001).T
        D = J * (RATE*f.response)
        error = f.goals[0] - (.65*f.markers[-1]+.35*body[-1]) - J@(f.response*(f.command-f.encoder))
        v = D.T @ np.linalg.solve(D@D.T+np.eye(3)*.35,error)
        d = drive+np.clip(RATE*np.clip(v,-.76,.76)-drive,-1.02*RATE,1.02*RATE)
        return np.clip(f.command+d,-.87*LIMIT,.87*LIMIT)-f.command-drive
