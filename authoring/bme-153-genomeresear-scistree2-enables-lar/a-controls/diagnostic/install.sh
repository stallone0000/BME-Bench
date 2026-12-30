set -eu
sed '/# 3. Rebuild native/,/^make -C/d; /# 5. Run public/,$d' /solution/solve.sh > /tmp/install.sh
bash /tmp/install.sh
sed -i '/        new_dbl = \[c for c/i\        print(em_round, "tau",round(tau_use,2), "min pos", [(cell_names[c],round(float(deltas[c]),2)) for c in np.argsort(deltas) if cell_names[c] in T][:4],"max neg",[(cell_names[c],round(float(deltas[c]),2)) for c in np.argsort(-deltas) if cell_names[c] not in T][:3])' clt_infer/cli.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=/workspace:/tests python3 /control/run.py
