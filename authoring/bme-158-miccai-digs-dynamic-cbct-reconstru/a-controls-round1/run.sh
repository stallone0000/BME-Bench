#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
id=bme-158-miccai-digs-dynamic-cbct-reconstru
task="$PWD/tasks/$id"
ctrl="$PWD/authoring/$id/a-controls"
case_name=$1
logdir="$ctrl/$case_name/${2:-dev}"
mkdir -p "$logdir"
if test -f "$logdir/results.json"; then
    echo 'Choose a new run label to preserve the previous receipt.' >&2
    exit 2
fi
tests="$task/tests"
if [[ -n "${3:-}" ]]; then
    tests="$logdir/alt-tests"
    mkdir -p "$tests"
    cp "$task/tests/"* "$tests/"
    printf '\nfrom dataclasses import replace\nREGIME_SPECS = [replace(s,seed=s.seed+%d) for s in REGIME_SPECS]\n' "$3" >> "$tests/phantom_gen.py"
fi
{
    date -u +%FT%TZ
    docker image inspect "bmebench-a-$id:r1" --format '{{.Id}} {{.Architecture}}'
    (cd "$task" && sha256sum task.toml environment/CONTRACT.md solution/solve.sh)
    (cd "$tests" && sha256sum *.py test.sh)
    (cd "$ctrl/$case_name" && sha256sum install.sh)
} > "$logdir/inputs.log"
echo "$(date -u +%FT%TZ) $case_name $logdir"
start=$(date +%s)
docker run --rm --network none --cpus=2 --memory=4g --gpus all \
    -v "$tests:/tests:ro" -v "$task/solution:/solution:ro" \
    -v "$ctrl/$case_name:/control:ro" -v "$logdir:/logs/verifier" \
    "bmebench-a-$id:r1" bash -ec 'bash /control/install.sh; bash /tests/test.sh' > "$logdir/console.log" 2>&1
echo "$(($(date +%s)-start))" > "$logdir/wall_seconds"
tail -4 "$logdir/console.log"
