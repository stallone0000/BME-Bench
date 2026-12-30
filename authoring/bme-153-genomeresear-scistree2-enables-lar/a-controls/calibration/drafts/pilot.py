import tempfile,sys,json,shutil
import numpy as np
import run_verifier as v
from pathlib import Path
dest=Path('/logs/verifier/data')
dest.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory() as tmp:
    regs=[v.simulate_reads_regime(x) for x in v.get_hidden_regimes_specs()]
    for reg in regs:
        case=v.run_single_regime(tmp,reg)
        print(case,flush=True)
        p=Path(tmp)/reg['id']/'out'
        np.savez(dest/(reg['id'][:3]+'.npz'),G=np.load(p/'genotypes.npy'),truth=reg['true_G'],names=reg['cell_names'],valid=np.isin(reg['cell_names'],reg['true_sing_names']),pred=np.isin(reg['cell_names'],[d['cell'] for d in json.loads((p/'doublets.json').read_text())['doublets']],invert=True))
    print(v.run_engine_suite(tmp,[v.simulate_engine_matrix(s) for s in v.get_engine_matrix_specs()]))
