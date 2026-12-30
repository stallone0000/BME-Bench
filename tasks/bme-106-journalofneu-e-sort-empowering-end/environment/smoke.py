"""One shape check, with artificial impulses. No quality assertions."""
import numpy as np
import torch
from dataset import Calibration
from model import Target
from utils import source_model, decode


def check(x, shape):
    assert type(x) is np.ndarray
    assert x.shape == shape and x.dtype == np.float32 and np.isfinite(x).all()


if __name__ == "__main__":
    torch.manual_seed(0)
    rng = np.random.default_rng(100)
    noise = rng.normal(0,10,(128,96,16)).astype('f')
    sites = np.array([(x,z) for z in range(0,128,16) for x in (-10,10)],'f')
    examples = noise[:36].reshape(6,6,96,16).copy()
    for unit in range(6):
        examples[unit,:,45:52,unit+4] -= 85
    templates = Calibration(examples,noise,sites).estimate()
    check(templates,(6,60,16))
    centers = np.array([100,240,351],dtype=np.int64)
    clips = examples[:3,0].copy()
    with torch.no_grad():
        features = source_model()[0](torch.from_numpy(clips[:,19:79])).numpy()
    logits = Target(6)(templates,noise,sites,480,centers,clips,features)
    check(logits,(3,33,6))
    assert decode(480,centers,logits).shape[1:]==(2,)
    print("Interface OK")
