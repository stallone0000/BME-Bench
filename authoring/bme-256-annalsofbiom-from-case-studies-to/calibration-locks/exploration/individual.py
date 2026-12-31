import sys, os, json, pathlib
import numpy as np
t=pathlib.Path('../../tasks')/pathlib.Path.cwd().name
sys.path.insert(0,str(t/'tests'))
sys.path.insert(1,str(t/'environment'))
from phantom import generate
from metrics import score
import importlib.util
def load(path):
    spec=importlib.util.spec_from_file_location("utils_registered",path)
    m=importlib.util.module_from_spec(spec)
    sys.modules["utils_registered"]=m
    spec.loader.exec_module(m)
    return m
ref=load('utils_registered.py')
import Dicoms_to_vtk as driver
strong=load('a-controls/strong_competent_baseline.py')
for i in range(12):
    for j in range(8):
        for seed in [16931,914493028]:
            p,u=generate(i,[seed,i,j])
            for model in ([ref,strong] if seed==16931 else [ref]):
                driver.reconstruct=model.reconstruct
                print(json.dumps(score(p,u,driver.process(**p)).tolist()),flush=True)
