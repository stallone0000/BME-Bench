# Modified 2026-12-30, GPL-3.0. Batch inference with external distance field.
import torch
import numpy as np
from .models import LBNN


class Geometry:
    def __init__(self, data):
        self.device = "cpu"
        self.phi = LBNN(48, hidden_sizes=[48], groups=24).double()
        state = {k: torch.tensor(data[k]) for k in self.phi.state_dict()}
        self.phi.load_state_dict(state)
        self.phi.eval()
        self.source = data["x"]
        self.score, self.direction = self.field(self.source)

    def field(self, source):
        shape = source.shape
        source = source.reshape(-1, 48)
        source = torch.tensor(source, dtype=torch.float64, device=self.device).requires_grad_(True)

        (direction,) = torch.autograd.grad(
            self.phi(source),
            source,
            create_graph=False,
            only_inputs=True,
            grad_outputs=torch.ones((source.size()[0], 1), device=source.device).double(),
        )
        return (-self.phi(source).detach().numpy().reshape(shape[:-1]),
                -direction.detach().numpy().reshape(shape))

    def transport(self, steps):
        source = torch.as_tensor(self.source[:, None])
        direction = -torch.as_tensor(self.direction[:, None])
        transported = source - torch.as_tensor(steps[..., None]) * direction
        return transported.cpu().detach().numpy()
