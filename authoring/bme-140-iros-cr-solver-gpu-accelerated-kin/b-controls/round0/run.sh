#!/bin/bash
set -eu
id=bme-140-iros-cr-solver-gpu-accelerated-kin
b=$PWD/authoring/$id/b-controls
t=$PWD/tasks/$id
img=bmebench-b-$id:verify
for variant in "$@"; do
  dir=$b/$variant
  mkdir -p "$dir"
  cp -r "$t/environment/arm" "$dir/"
  if [[ $variant == standalone-bypass ]]; then
    cp "$b/standalone.py" "$dir/"
    docker run --rm --network=none -v "$dir:/workspace" -v "$t/tests:/tests:ro" -e PYTHONPATH=/tests $img bash -c 'python3 -m py_compile standalone.py && python3 -c "import fixtures,numpy; numpy.savez(\"/tmp/input.npz\",**fixtures.generate(0)[0])" && python3 standalone.py /tmp/input.npz'
  elif [[ $variant != nop ]]; then
    sed -i '/# TODO implement the calibrated/,$d' "$dir/arm/tdcr_robot.py"
    cat >>"$dir/arm/tdcr_robot.py" <<'PY'
        w=case['lag'][...,None]
        x=(1-w)*command+w*np.vstack([command[:1],command[:-1]])
        return (case['gain']@x[...,None])[...,0]+case['bias']
PY
    if [[ $variant == strong-competent-baseline ]]; then
        cp "$b/strong.py" "$dir/arm/traj_optimizer.py"
    fi
  fi
  docker run --rm --memory=3g --cpus=2 --network=none -v "$dir:/workspace:ro" -v "$dir:/logs/verifier" -v "$t/tests:/tests:ro" "$img" bash /tests/test.sh
  head -6 "$dir/results.json"
done
