#!/bin/bash
set -eu
cd "$(dirname "$0")"
task="$(realpath ../../../tasks/bme-120-ieeejbhi-codephys-robust-video-bas)"
docker build --network none -t bmebench-b-bme-120-ieeejbhi-codephys-robust-video-bas:verify "$task/environment" >/dev/null
for name in "$@"; do
 mkdir -p "$name"
 docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g -v "$task/tests:/source:ro" -v "$PWD:/private:ro" -v "$PWD/$name:/logs/verifier" bmebench-b-bme-120-ieeejbhi-codephys-robust-video-bas:verify bash -ec '
 cp -r /source /tests
 case "$1" in
 nop) ;;
 standalone) cp /private/standalone.py .; python3 -m py_compile standalone.py ;;
 *) cp "/private/$1.py" estimator.py
 sed -i "s/raise NotImplementedError/from estimator import measure\n        return measure(rgb,reference,response,lag)/" spatial.py
 sed -i "s/raise NotImplementedError/from estimator import estimate\n        return estimate(traces,gain,lag)/" pulse.py ;;
 esac
 /tests/test.sh
 chmod 755 /logs/verifier
 tail -14 /logs/verifier/results.json
 ' bash "$name"
done
