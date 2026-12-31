#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-236-bioinformati-molpif-a-parameter-in"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-236-bioinformati-molpif-a-parameter-in/b-controls/r2_blind"
R1_WIN="/data/shared/benchmarks/bme-bench/authoring/bme-236-bioinformati-molpif-a-parameter-in/a-controls/r1_winner"
IMG="bmebench-b-bme-236-bioinformati-molpif-a-parameter-in:verify"

run_one() {
    local name="$1"
    local install_cmd="$2"
    local logdir="${CTRL_DIR}/logs/${name}"
    rm -rf "${logdir}" && mkdir -p "${logdir}"
    echo ">>> Running control: ${name}"
    docker run --rm --cpus=2 \
        -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        -v "${TASK_DIR}/tests:/tests:ro" \
        -v "${CTRL_DIR}:/ctrl:ro" \
        -v "${R1_WIN}:/r1_winner:ro" \
        -v "${logdir}:/logs/verifier" \
        "${IMG}" bash -c "set -euo pipefail
${install_cmd}
/tests/test.sh"
    echo "    reward=$(cat "${logdir}/reward.txt")"
}

# Control 2: standalone-bypass (replaces reconstruct() bypassing GaussianSmearing & subclass dispatch)
run_one "standalone_bypass" '
cat > /workspace/core/models/model.py << "PYEOF"
import numpy as np
from .bridge import BFNBase
class ScoreModel(BFNBase):
    def reconstruct(self, case):
        H = case["xyz"].shape[0]
        N = case["obs"].shape[0]
        mass = np.full((H, N, N), 1.0 / (H * N), dtype=np.float64)
        bonds = np.zeros((N, N), dtype=np.float64)
        poses = np.zeros(8, dtype=np.int64)
        labels = np.tile(np.arange(N, dtype=np.int64), (8, 1))
        return dict(mass=mass, bonds=bonds, poses=poses, labels=labels)
    def interdependency_modeling(self, case):
        raise NotImplementedError
    def sample(self, case, contacts, mass, bonds):
        raise NotImplementedError
PYEOF
'

# Controls 3-6: independent Role B algorithmic controls preserving exact prefix/bridge/common
for mode in decoupled_static_drift strong_rowwise_robust strong_segmented_wls strong_em_iid_sample; do
    run_one "${mode}" "
cp /ctrl/ctrl_shared_dp.c /ctrl/ctrl_solvers.py /workspace/core/models/
gcc -O3 -shared -fPIC /workspace/core/models/ctrl_shared_dp.c -o /workspace/core/models/libctrl_dp.so -lm
python3 - << 'PYEOF'
p = '/workspace/core/models/model.py'
data = open(p, 'rb').read()
marker = b'    def interdependency_modeling('
prefix = data[:data.index(marker) + len(marker)]
body = '''self, case):
        from .ctrl_solvers import solve_interdep
        mass, bonds, cache = solve_interdep(case, '${mode}')
        self._ctrl_cache = cache
        return mass, bonds

    def sample(self, case, contacts, mass, bonds):
        from .ctrl_solvers import solve_sample
        return solve_sample(case, contacts, mass, bonds, self._ctrl_cache, '${mode}')
'''.encode()
open(p, 'wb').write(prefix + body)
PYEOF
"
done

# Control 7: archived Round 1 winning strategy (Harbor gpt-6.2-sol medium)
run_one "r1_winner" '
cp -r /r1_winner/core/* /workspace/core/
'
