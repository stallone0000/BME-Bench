#!/bin/bash
set -eu
cd "$(dirname "$0")"
task=../../../tasks/bme-123-ieeetmc-radarode-an-ode-embedded-d
mode=$1
mkdir -p "$mode"
cp -r "$task/environment/nets" "$mode/"
case "$mode" in
    nop) ;;
    standalone-bypass) cp strong.py "$mode/predict.py" ;;
    static|strong)
        for head in decoder ODE_solver; do sed -i "/# EDIT BELOW/q" "$mode/nets/$head.py"; done
        echo '        return radar, quiet, kernel, count' >> "$mode/nets/decoder.py"
        echo '        return estimate(*x)' >> "$mode/nets/ODE_solver.py"
        cat strong.py >> "$mode/nets/ODE_solver.py"
        if [ "$mode" = static ]; then sed -i 's/return np.column_stack((r,s,d))/return np.column_stack((r,s*0,d*0))/' "$mode/nets/ODE_solver.py"; fi ;;
esac
docker run --rm --network none --memory 4g --cpus 2 -v "$PWD/$mode:/workspace:ro" -v "$PWD/$task/tests:/tests:ro" -v "$PWD/$mode:/logs/verifier" b123check bash /tests/test.sh > "$mode/run.log" 2>&1
cat "$mode/reward.txt"
