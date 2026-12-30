#!/bin/bash
# Round-3 B replay: run controls (and oracle) through the frozen 128-case hidden verifier
# in an offline, 2-CPU, 4 GiB container. Usage: run3.sh NAME...
set -eu
id=bme-139-miccai-distilling-temporal-coheren
root=/data/shared/benchmarks/bme-bench
base=$root/tasks/$id
here=$root/authoring/$id/b-controls
img=bmebench-b-$id:verify
for name in "$@"; do
  dir=$here/r3/$name
  rm -rf "$dir"; mkdir -p "$dir/logs"
  cp -r "$base/environment/src" "$dir/src"
  case $name in
    nop) ;;
    oracle)
      sed -i '/^def register(/,$d' "$dir/src/utils/ultrasound_flow.py"
      cat "$base/solution/registration.py" >>"$dir/src/utils/ultrasound_flow.py"
      cp "$base/solution/repair.py" "$dir/src/train.py";;
    *)
      [ -f "$here/r2-src/$name/flow.py" ] && cp "$here/r2-src/$name/flow.py" "$dir/src/utils/ultrasound_flow.py"
      [ -f "$here/r2-src/$name/train.py" ] && cp "$here/r2-src/$name/train.py" "$dir/src/train.py"
      [ -f "$here/r2-src/$name/pipeline.py" ] && cp "$here/r2-src/$name/pipeline.py" "$dir/src/pipeline.py"
      true;;
  esac
  t=$(mktemp -d); cp -p "$base/tests/"* "$t/"
  start=$(date +%s.%N)
  docker run --rm --network none --cpus 2 --memory 4g -v "$t:/tests" -v "$dir/src:/workspace/src" \
    -v "$dir/logs:/logs/verifier" "$img" bash -c 'bash /tests/test.sh; echo peak $(cat /sys/fs/cgroup/memory.peak 2>/dev/null)' >"$dir/run.log" 2>&1 || true
  end=$(date +%s.%N)
  rm -rf "$t" 2>/dev/null || docker run --rm -v "$t:/t" "$img" rm -rf /t/*
  rmdir "$t" 2>/dev/null || true
  echo "$name reward=$(cat "$dir/logs/reward.txt") seconds=$(echo "$end - $start" | bc) $(tail -1 "$dir/run.log")"
done
