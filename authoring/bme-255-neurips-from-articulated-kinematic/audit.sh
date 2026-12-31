#!/bin/bash
set -eu
cd "$(dirname "$0")"
a=$PWD
id=${PWD##*/}
cd "../../tasks/$id"
if grep -riEn 'NeurIPS|github|arxiv|gitlab|doi\b|Bohan|Shuojue|Baorui|Xianda|Erli Zhang|Youqi|Junfeng|Daguang|Qi Dou|Xin Jin|Wenjun|Hao Zhao|Yueming|kvlr|kasa|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|2605\.08712|3e6730d|articulated kinematics to' .; then exit 1; fi
test -z "$(find . -type l -print)"
test -x solution/solve.sh && test -x tests/test.sh
/data/shared/envs/harbor-bench/bin/python - <<'PY'
from pathlib import Path
from harbor.models.task.task import Task
from importlib.metadata import version
assert version('harbor')=='0.28.0'
task=Task('.')
assert task.config.environment.gpus==0 and task.config.verifier.environment is None
assert task.config.environment.cpus==2
for p in Path('.').rglob('*.py'):
    compile(p.read_bytes(), str(p),'exec')
PY
{
echo "# Public handoff for round 2"
echo
echo 'Harbor 0.28.0 parsed the task. CPU only. Public files were inspected and the full task tree scanned for source identifiers, author names, repository links, local paths, machine and account identifiers and mirror strings. No provenance or anonymity leaks found. Apache 2.0 text retained, no archive or symlink. Only the environment is copied into the image. One stationary smoke fixture.'
echo
echo 'The single entry point is reconstruct in action_utils.py. CONTRACT.md specifies the two telemetry clocks, the observation model, four operating regimes, boundary and sensor checks, all error definitions and all 25 ceilings. Compare every local mean to its own row. The pooled row is separately binding.'
echo
echo 'SHA-256 relative to the task directory'
echo
echo '```'
find environment -type f -print | LC_ALL=C sort | xargs sha256sum
sha256sum instruction.md task.toml
echo '```'
} > "$a/PUBLIC-HANDOFF.md"
