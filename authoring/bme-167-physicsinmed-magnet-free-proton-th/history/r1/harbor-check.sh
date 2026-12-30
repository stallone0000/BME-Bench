#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$PWD")
jobs=$(realpath ../../synth/a-repair-jobs)
tag=$(date +%s)
for agent in oracle nop; do
    job=$id-$agent-$tag
    cfg=results/repair/harbor-$agent.yaml
    cat >"$cfg" <<YAML
job_name: $job
jobs_dir: $jobs
n_attempts: 1
orchestrator:
  n_concurrent_trials: 1
environment:
  type: docker
  delete: true
  force_build: true
agents:
  - name: $agent
tasks:
  - path: $(realpath "../../tasks/$id")
YAML
    HARBOR_FORCE_IPV4=1 /data/shared/envs/harbor-bench/bin/harbor run -c "$cfg" > "results/repair/harbor-$agent.log" 2>&1
    python3 - "$jobs/$job" "$agent" <<'PY'
import sys,json
from pathlib import Path
job,agent=sys.argv[1:]
trial,=Path(job).glob("*/result.json")
result=json.loads(trial.read_text())
assert result['exception_info'] is None, result['exception_info']
reward=result['verifier_result']['rewards']['reward']
print(agent,trial,reward)
assert reward==float(agent=='oracle')
PY
done
