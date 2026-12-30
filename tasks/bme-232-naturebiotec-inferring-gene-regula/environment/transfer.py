"""Local single-target expression model and atlas transfer."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

output_size = 1

class Net(nn.Module):
    def __init__(self,input_size,activef):
        super(Net, self).__init__()
        self.fc1 = nn.Linear(input_size, 64)
        self.fc2 = nn.Linear(64, 16)
        self.fc3 = nn.Linear(16, output_size)
        self.activef=activef
    def forward(self, x):
        if self.activef=='ReLU':
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
        if self.activef=='sigmoid':
            x = F.sigmoid(self.fc1(x))
            x = F.sigmoid(self.fc2(x))
        if self.activef=='tanh':
            x = F.tanh(self.fc1(x))
            x = F.tanh(self.fc2(x))
        x = self.fc3(x)
        return x

#EWC
def EWC(fisher,params,net):
    params_n = list(net.parameters())
    EWC=0
    i=0
    p=params_n[0]
    cost=(p-params[i])*fisher*(p-params[i])
    EWC=EWC+cost.sum()
    return EWC


def graph(AA):
    eps = 1e-12
    r, t = AA.shape
    adj_matrix = np.zeros((t+r, t+r))
    adj_matrix[:t,-r:]=AA.T
    adj_matrix[-r:,:t]=AA
    A = torch.tensor(adj_matrix, dtype=torch.float64)
    D = torch.diag(A.sum(1))
    degree = A.sum(dim=1)
    degree += eps
    D_sqrt_inv = 1 / degree.sqrt()
    D_sqrt_inv = torch.diag(D_sqrt_inv)
    L = D_sqrt_inv@(D - A)@D_sqrt_inv
    return L


def model(case, change):
    net = Net(len(change), 'ReLU').double()
    with torch.no_grad():
        for p, key in zip(net.parameters(), ('w','b','v','c','u','h')):
            p.copy_(torch.as_tensor(case[key]))
        net.fc1.weight.add_(torch.as_tensor(case['direction'] * change))
    return net.eval()


def penalty(case, change):
    net = model(case, change)
    ref = torch.as_tensor(case['w'])
    diff = net.fc1.weight - ref
    return (EWC(torch.as_tensor(case['precision']), [ref], net)
            + case['smooth'] * torch.trace(diff @ graph(case['motif']) @ diff.T))


# EDIT BELOW
def infer(case):
    """Return the incoming context transfer for this release in panel order."""
    raise NotImplementedError
