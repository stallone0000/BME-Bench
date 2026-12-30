from workload_gen import get_hidden_regimes_specs, simulate_reads_regime
from clt_infer.cli import run_pipeline
import numpy as np, json
from pathlib import Path
for i,spec in enumerate(get_hidden_regimes_specs()):
    reg=simulate_reads_regime(spec)
    p=Path('/logs/verifier')/str(i)
    p.mkdir(exist_ok=True)
    np.savez(p/'in.npz',**{k:reg[k] for k in ('ref_counts','alt_counts','cell_names','site_names')})
    run_pipeline(p/'in.npz',str(p),threads=2,seed=7)
    np.save(p/'truth.npy',reg['true_G'][:,[x in reg['true_sing_names'] for x in reg['cell_names']]])
    print(i,flush=True)
