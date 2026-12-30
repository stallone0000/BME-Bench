import sys
sys.path[:0] = ['/workspace','/tests']
import camera, phantom, numpy as np
from metrics import evaluate
# Preserve synthesis, evaluate the base projection in the measurement branch only.
original = camera.instrument
def base():
    block = original()
    block.forward = block.linear.forward
    return block
camera.instrument = base
losses=[]
for name in phantom.DOMAINS:
    args, truth = phantom.make(name,0)
    rgb = base().linear(__import__('torch').from_numpy(args[0])).numpy()
    rgb = base().recover(rgb,args[2],args[3])
    error = np.linalg.norm((rgb-truth[0])[:,60:-60])/np.linalg.norm(truth[0][:,60:-60])
    losses.append(error)
    print(name, error)
print('mean optical error',np.mean(losses))
