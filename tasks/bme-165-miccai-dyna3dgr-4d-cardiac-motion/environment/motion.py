import numpy as np

def fit(case, lib):
    """Replace the identity initialization. See CONTRACT.md."""
    frames, nodes = len(case['time']), len(case['nodes'])
    return (np.zeros((frames, nodes, 3)), np.ones((frames, nodes, 3)),
            case['peak'].copy())
