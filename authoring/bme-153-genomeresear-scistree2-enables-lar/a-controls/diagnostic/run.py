from clt_infer import cli
from workload_gen import *
for i in [17,14,16,15,12,4,7,8,1]:
    reg=simulate_reads_regime(get_hidden_regimes_specs()[i])
    print(i+1,reg['id'])
    np.savez('/tmp/in.npz',**{k:reg[k] for k in ('ref_counts','alt_counts','cell_names','site_names')})
    cli.T=reg['true_dbl_names']
    cli.run_pipeline('/tmp/in.npz','/tmp/test',threads=2,seed=7)
