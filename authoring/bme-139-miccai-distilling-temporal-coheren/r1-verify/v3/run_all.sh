#!/bin/bash
set -eu
ROOT=/data/shared/benchmarks/bme-bench
TASK=$ROOT/tasks/bme-139-miccai-distilling-temporal-coheren
CTRL=$ROOT/authoring/bme-139-miccai-distilling-temporal-coheren/a-controls
OUT=$ROOT/authoring/bme-139-miccai-distilling-temporal-coheren/r1-verify/v3
IMG=bmebench-a-bme-139-miccai-distilling-temporal-coheren:r1

# Draw 3 brand-new unseen CSPRNG validation seeds
read -r S1 S2 S3 <<< "$(python3 -c 'import os; print(" ".join(str(int.from_bytes(os.urandom(4),"little") & 0x7fffffff) for _ in range(3)))')"
printf '{"val_seeds": [%s, %s, %s]}\n' "$S1" "$S2" "$S3" > "$OUT/val_seeds.json"
echo "Validation CSPRNG seeds: $S1 $S2 $S3"

run_oracle() {
  local name=$1 seed=$2
  mkdir -p "$OUT/$name"
  local cmd="cp -r /tests_src /tests"
  if [ "$seed" != "default" ]; then
    cmd="$cmd && sed -i 's/^HIDDEN_SEED = .*/HIDDEN_SEED = $seed/' /tests/phantom.py"
  fi
  cmd="$cmd && bash /solution/solve.sh && bash /tests/test.sh && chmod 666 /logs/verifier/*"
  docker run --rm --network none --cpus 2 --memory 4g \
    -v "$TASK/solution:/solution:ro" \
    -v "$TASK/tests:/tests_src:ro" \
    -v "$OUT/$name:/logs/verifier" \
    "$IMG" bash -c "$cmd" >"$OUT/$name.log" 2>&1
  echo "DONE $name reward=$(cat "$OUT/$name/reward.txt")"
}

run_ctrl() {
  local name=$1
  mkdir -p "$OUT/ctrl_$name"
  docker run --rm --network none --cpus 2 --memory 4g \
    -v "$CTRL:/controls:ro" \
    -v "$TASK/tests:/tests_src:ro" \
    -v "$OUT/ctrl_$name:/logs/verifier" \
    "$IMG" bash -c "cp -r /tests_src /tests && bash /controls/$name/apply.sh && bash /tests/test.sh && chmod 666 /logs/verifier/*" >"$OUT/ctrl_$name.log" 2>&1
  echo "DONE ctrl_$name reward=$(cat "$OUT/ctrl_$name/reward.txt")"
}

# Wave 1: Oracle repeat + 3 fresh unseen CSPRNG seeds + fast controls
run_oracle oracle_dev_2 default &
run_oracle oracle_val_1 "$S1" &
run_oracle oracle_val_2 "$S2" &
run_oracle oracle_val_3 "$S3" &
run_ctrl nop &
run_ctrl standalone_bypass &
wait

# Wave 2: Heavy controls (r0_winner, r0_winner_nocond, strong_competent_baseline, strong_r1_linear, decoupled_or_static)
run_ctrl r0_winner &
run_ctrl r0_winner_nocond &
run_ctrl strong_competent_baseline &
run_ctrl strong_r1_linear &
run_ctrl decoupled_or_static &
wait

echo "ALL VERIFICATION WAVES COMPLETE"
