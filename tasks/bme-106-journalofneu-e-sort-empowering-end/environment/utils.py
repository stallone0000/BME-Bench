# GPL-3.0. Modified 2026-12-30 for CPU, absolute alignment and chunk continuity.
import torch
from model import backbone, classifier
import json
from pathlib import Path


def peaks(pred, th):
    num_points = 17
    triangle_kernel = torch.cat([torch.linspace(0,1,(num_points+3)//2)[:-1],
                                 torch.linspace(1,0,(num_points+3)//2)])[1:-1]
    triangle_kernel = triangle_kernel[None][None]
    pred = torch.nn.functional.conv1d(input=pred[None].permute([2,0,1]),
                                      weight=triangle_kernel, padding=8)[:,0,:]
    mid = pred[:,1:-1] >= th
    left = (pred[:,1:-1] - pred[:,0:-2]) >= 0
    right = (pred[:,1:-1] - pred[:,2:]) >= 0
    indices = (mid*left*right).nonzero(as_tuple=True)
    return indices[1]+1, indices[0]


def source_model():
    model = torch.nn.Sequential(backbone(), classifier(1))
    weights = json.loads(Path(__file__).with_name("source.json").read_text())
    model.load_state_dict({k: torch.tensor(v) for k,v in weights.items()})
    return model.eval()


@torch.no_grad()
def acquire(model, recording):
    traces = []
    for i in range((len(recording)-59+9999)//10000):
        selected_slices = recording[10000*i:10000*(i+1)+60-1].unfold(dimension=0, size=60, step=1).permute([0,2,1])
        traces.append(model(selected_slices))
    pred = torch.cat(traces)
    centers = peaks(pred, 0.32)[0] + 29
    centers = centers[(centers >= 48) & (centers <= len(recording)-48)]
    clips = recording[centers[:,None]+torch.arange(-48,48)]
    return centers.numpy(), clips.numpy(), model[0](clips[:,19:79]).numpy()


def decode(samples, centers, logits):
    dense = torch.zeros(samples, logits.shape[-1])
    rows = torch.as_tensor(centers)[:,None] + torch.arange(-16,17)
    dense.scatter_reduce_(0, rows.reshape(-1,1).expand(-1,logits.shape[-1]), torch.from_numpy(logits).sigmoid().flatten(0,1),
                        "amax", include_self=True)
    return torch.stack(peaks(dense, 1.8), 1).numpy()
