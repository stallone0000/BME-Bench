import torch
def predict(record):
    return torch.corrcoef(record['pilot'].T)
