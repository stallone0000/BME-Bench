"""Private instrumentation for measuring the effect of the refinement step."""
import sys
sys.path.insert(0, '/tests')
sys.path.append('/workspace')
import grade
import training
import torch

def supervised(labeled, unlabeled, query):
    with torch.no_grad():
        return training.Regression(*labeled)(query).exp().numpy()

training.train = supervised
print("teacher-only reward", int(grade.run(286731)))
