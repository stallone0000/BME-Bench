#!/bin/bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-178-npjdigitalme-identification-of-dig"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-178-npjdigitalme-identification-of-dig/b-controls"
IMG="bmebench-b-bme-178-npjdigitalme-identification-of-dig:verify"

run_one() {
    local name="$1"
    local runsim_src="$2"
    local eval_src="$3"
    echo "=== Running Control: $name ==="
    local out_json="$CTRL_DIR/result_${name}.json"
    local out_rew="$CTRL_DIR/reward_${name}.txt"
    docker run --rm \
        -v "$TASK_DIR/tests:/tests:ro" \
        -v "$runsim_src:/tmp/cand_runSim.hpp:ro" \
        -v "$eval_src:/tmp/cand_evaluateModel.py:ro" \
        -v "$CTRL_DIR:/out:rw" \
        "$IMG" bash -c "
            cp /tmp/cand_runSim.hpp /workspace/runSim.hpp
            cp /tmp/cand_evaluateModel.py /workspace/evaluateModel.py
            /tests/test.sh
            cp /logs/verifier/results.json /out/result_${name}.json
            cp /logs/verifier/reward.txt /out/reward_${name}.txt
        "
    python3 -c "
import json
d = json.load(open('$out_json'))
print('  reward:', d['reward'], 'counts:', d['counts'], 'elapsed:', d['metrics'].get('total_elapsed_sec'))
p = d['metrics'].get('pooled', {})
if p:
    print('  pooled:', {k: (round(v, 4) if v is not None else None) for k, v in p.items()})
failed_fams = [k for k, v in d['families'].items() if v['fail'] > 0]
print('  failed_families (' + str(len(failed_fams)) + '):', failed_fams[:6], ('...' if len(failed_fams) > 6 else ''))
"
}

run_one "1_nop" "$TASK_DIR/environment/runSim.hpp" "$TASK_DIR/environment/evaluateModel.py"
run_one "2_bypass" "$TASK_DIR/tests/reference.hpp" "$CTRL_DIR/control2_bypass_evaluateModel.py"
run_one "3_naive" "$TASK_DIR/tests/reference.hpp" "$CTRL_DIR/control3_naive_evaluateModel.py"
run_one "4_strong_baseline" "$TASK_DIR/tests/reference.hpp" "$CTRL_DIR/control4_strong_baseline_evaluateModel.py"
