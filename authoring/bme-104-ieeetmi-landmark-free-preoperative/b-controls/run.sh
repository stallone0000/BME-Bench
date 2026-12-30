#!/bin/bash
set -eu
id=bme-104-ieeetmi-landmark-free-preoperative
t=$PWD/tasks/$id
b=$PWD/authoring/$id/b-controls
for mode in standalone-bypass static archived strong-competent-baseline; do
  d=$(mktemp -d)
  cp -r "$t/environment" "$d/work"
  cp -r "$t/tests" "$d/tests"
  mkdir -p "$b/$mode"
  m=$d/work/models
  if [[ $mode == standalone-bypass ]]; then
    echo 'def estimate(raw): return [1.0]*1630' > "$d/work/engine.py"
  else
    cp "$b/classical.py" "$m/"
    if [[ $mode == strong-competent-baseline ]]; then cp "$b/strong.py" "$m/classical.py"; fi
    sed -i '/raise NotImplementedError/c\        from .classical import pose\n        return pose(frame)' "$m/matching.py"
    if [[ $mode == static ]]; then
      sed -i '/raise NotImplementedError/c\        return initial[0],np.zeros(3),np.zeros(3),np.zeros(6),np.zeros(16)' "$m/deform.py"
    else
      sed -i '/raise NotImplementedError/c\        from .classical import refine\n        return refine(frame,initial)' "$m/deform.py"
    fi
  fi
  docker run --rm --cpus 2 --memory 4g --network none -v "$d/work:/workspace:ro" -v "$d/tests:/tests" -v "$b/$mode:/logs" bmebench-base-imaging-gpu:arm64 bash /tests/test.sh
  docker run --rm --network none -v "$b/$mode:/out" bmebench-base-imaging-gpu:arm64 chown -R "$UID" /out/verifier
  docker run --rm -v "$d/tests:/tests" bmebench-base-imaging-gpu:arm64 chmod 755 /tests
  python3 -c "import shutil,sys; shutil.rmtree(sys.argv[1])" "$d"
done
