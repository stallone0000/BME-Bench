"""Port the recovered winner's grid, polynomial predictor and nested risk quadrature."""

from pathlib import Path

root = Path(__file__).resolve().parents[1] / "a-controls"
s = (root / "r1_winner/sampling.py").read_text()
bridge = (
    (root / "strong_competent_baseline.py").read_text().split("def group", 1)[1].split("OFFSET =", 1)[0]
)
s = s[: s.index("def _parity_transform")] + "def group" + bridge + s[s.index("def _clock") :]
s = (
    s[: s.index("    def __init__(self, sigma")]
    + """    def __init__(self, op, mu):
        self.op = op
        self.sigma = op.s
        self.sigma_squared = op.var
        self.noise = op.y0
        self.mu = mu

"""
    + s[s.index("    def _mode_integrals") :]
)
s = s.replace("offset, memory = state", "offset, h, l = state").replace(
    "return offset + increment, memory", "return offset + increment, h, l"
)
s = s.replace("_MODE_LIMIT = 2.15", "_MODE_LIMIT = 2.54").replace(
    "free_velocity = self.center + (", "free_velocity = ("
)
i = s.index("        velocity = _parity_transform")
j = s.index("def _forecast_size")
s = (
    s[:i]
    + """        velocity = native((self.op.line + mv(self.op.U,free_velocity)).flatten(0,1))
        velocity = velocity.view(len(points),*self.mu.shape)
        energy = (-log_variance).exp() * (velocity - self.mu).square()
        risk = energy / (1 + energy)
        def forcing(rate):
            weights = .5*rate*elapsed*_RISK_WEIGHTS*np.exp(-rate*ages)
            return (torch.from_numpy(weights) @ risk.flatten(1)).reshape(self.mu.shape)
        fast,slow = forcing(10),forcing(1.75)
        eh,el=math.exp(-10*elapsed),math.exp(-1.75*elapsed)
        return (offset + increments[-1],eh*h+fast,
                el*l+spread((1.75*(el-eh)*h+10*slow-1.75*fast)/8.25))


"""
    + s[j:]
)
i = s.index("    noise = _parity_transform")
j = s.index("    anchor = 0", i)
s = (
    s[:i]
    + """    op=Bridge(probe,z0,mu,sigma)
    quadrature=_Quadrature(op,mu)
    grid=_query_grid(budget)
    monitor=_clock(_MONITOR_TIME)

    def coefficient_state(t, offset):
        return op.x(t,op.y0 + offset)

    def evaluate(t,state):
        offset,h,l=state
        y=op.y0+offset.clamp(-_MODE_LIMIT,_MODE_LIMIT)
        v,logs,_=probe(t,op.x(t,y).clamp(-32,32),(.6*h+.4*l).clamp(0,1))
        return op.mode(t,y,v).clamp(-_MODE_LIMIT,_MODE_LIMIT),logs[:,:,None,None,None]

    anchor_state=(torch.zeros_like(op.y0),torch.zeros_like(z0),probe.carry)
"""
    + s[j:]
)
s = (
    s.replace("middle, _ = quadrature", "middle, _, _ = quadrature")
    .replace("offset, history = quadrature", "offset, h, l = quadrature")
    .replace("history.clamp(0, 1)", "(.6*h+.4*l).clamp(0,1)")
)
(root / "adapted_winner.py").write_text(s)
