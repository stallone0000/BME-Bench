import torch
from interface import reconstruct

torch.manual_seed(1)
grid = torch.arange(24) - 11.5
body = (grid[:, None]**2 + grid**2 < 100)[None, None]
table = torch.tensor([[[.8,.6,.1],[.43,.25,.2],[.58,.42,.3],[.32,.6,.3],
                       [.16,.78,.1],[.64,.27,.2],[.48,.85,.9]]])
x1 = body * .43
args = x1, x1/2, body, table, torch.tensor([85]), x1*.8, torch.tensor([.02]), torch.tensor([2]), torch.ones(1,4)
print([v.shape for v in reconstruct(*args)])
