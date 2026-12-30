"""Control 3: Decoupled / static-sleeve-thermal controller (ignores sleeve reactions, sleeve centering, and thermal spheres)."""
from pathlib import Path

root = Path("/workspace/wbc")
cos_src = root / "cosserat.py"
cos_src.write_text(
    cos_src.read_text().split("    def observe(")[0]
    + """    def observe(self, frame):
        # Decoupled observer: uses nominal encoder with basic static guide routing, ignores backlash/sleeves/thermal/loads
        if frame.k == 0:
            self._m = np.zeros(9)
        e = frame.encoder
        self._m = 0.86 * self._m + 0.14 * e
        x = e - self._m
        q = e.copy()
        q[1:3] -= 0.145 * x[1:3]
        q[4:6] -= 0.145 * x[4:6] + 0.21 * np.array([-e[2], e[1]])
        q[7:9] += -0.145 * x[7:9] + 0.24 * np.array([-e[5], e[4]]) - 0.11 * e[1:3]
        self.set_loads((0.0, 0.0, -float(frame.weight)), (0.0, 0.0, -1.0))
        P = self.shape(q * 0.001, warm=False)[0] * 1000.0
        return P - frame.prior
"""
)

ctrl_src = root / "control_node.py"
ctrl_src.write_text(
    ctrl_src.read_text().split("    def advance(")[0]
    + """    def advance(self, frame, body, drive):
        from .runtime import RATE
        if frame.k == 0:
            self._q = np.zeros(9)
        # Minimum-norm tip+axis IK ignoring sleeves, spheres, thermal take-up, and 1-tick delay
        rob = self.robot
        rob.set_loads((0.0, 0.0, -float(frame.weight)), (0.0, 0.0, -1.0))
        q = self._q.copy()
        eps = 2e-3
        for _ in range(2):
            qs = np.tile(q, (10, 1))
            for i in range(9):
                qs[i + 1, i] += eps
            Ps = rob.shape(qs * 0.001, warm=False) * 1000.0
            P0 = Ps[0]
            ch0 = P0[30] - P0[25]
            V0 = ch0 / np.linalg.norm(ch0)
            J_tip = np.column_stack([(Ps[i + 1, 30] - P0[30]) / eps for i in range(9)])
            J_aim = np.column_stack([30.0 * ((Ps[i + 1, 30] - Ps[i + 1, 25]) / np.linalg.norm(Ps[i + 1, 30] - Ps[i + 1, 25]) - V0) / eps for i in range(9)])
            A = np.vstack([4.0 * J_tip, 2.0 * J_aim, 0.4 * np.eye(9)])
            b = np.concatenate([4.0 * (frame.goals[0] - P0[30]), 2.0 * 30.0 * (frame.axis - V0), -0.4 * q])
            q = np.clip(q + np.linalg.solve(A.T @ A + 0.05 * np.eye(9), A.T @ b), -0.78 * LIMIT, 0.78 * LIMIT)
        self._q = q
        d = np.clip(0.45 * (q - frame.command), -0.74 * RATE, 0.74 * RATE)
        c_new = np.clip(frame.command + d, -0.85 * LIMIT, 0.85 * LIMIT)
        return np.clip(c_new - frame.command - drive, -1.0 * RATE, 1.0 * RATE)
"""
)
