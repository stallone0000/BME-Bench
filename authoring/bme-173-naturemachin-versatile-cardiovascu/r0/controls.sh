set -eu
for c in nop standalone_bypass decoupled_or_static strong_competent_baseline; do
  bash check.sh "$c" >"$c.log" 2>&1
  tail -6 "$c.log"
done
