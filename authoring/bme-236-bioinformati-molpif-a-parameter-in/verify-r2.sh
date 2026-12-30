#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")" && pwd)
t=$(realpath "$a/../../tasks/$(basename "$a")")
for run in "$@";do
  seed=784193
  install="bash /controls/$run/solve.sh"
  case "$run" in
    dev*|fresh*|cal*) install='bash /solution/solve.sh; python3 smoke.py';;
  esac
  if [[ $run == fresh* ]];then
    seed=$((16#$(sha256sum "$t/environment/CONTRACT.md" | cut -c1-8)))
  fi
  if [[ $run == cal2 ]];then seed=120436;fi
  echo "$run $seed"
  export TEST_DIR="$t/tests"
  if [[ $seed != 784193 ]];then
    TEST_DIR=$(mktemp -d "$a/validation.XXXXXX")
    trap 'if [[ "$TEST_DIR" == "$a"/validation.* ]]; then rm -rf "$TEST_DIR"; fi' EXIT
    cp -r "$t/tests/." "$TEST_DIR/"
    sed -i "s/seed=784193/seed=$seed/" "$TEST_DIR/grade.py"
    diff -u "$t/tests/grade.py" "$TEST_DIR/grade.py" || test $? = 1
  fi
  bash "$a/run-r2.sh" "$run" "
    $install
    cd /workspace
    echo $seed >/logs/verifier/seed.txt
    start=\$(date +%s%N)
    bash /tests/test.sh
    echo \$(( (\$(date +%s%N)-start)/1000000 )) >/logs/verifier/wall_ms
    cat /logs/verifier/{reward.txt,wall_ms}
    test -s /logs/verifier/results.json"
  if [[ "$TEST_DIR" == "$a"/validation.* ]]; then rm -rf "$TEST_DIR"; fi
done
