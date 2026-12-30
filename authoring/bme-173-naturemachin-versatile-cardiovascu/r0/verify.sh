set -eu
bash check.sh build > final-build.log 2>&1
for suite in dev fresh; do
  for j in 1 2; do
    bash check.sh oracle "$suite" > "$suite$j.log" 2>&1
    tail -4 "$suite$j.log"
  done
done
