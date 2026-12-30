#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-235-bioinformati-ascend-scalable-two-t"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-235-bioinformati-ascend-scalable-two-t/b-controls"
IMG="bmebench-b-bme-235-bioinformati-ascend-scalable-two-t:verify"
OUT_DIR="$CTRL_DIR/results"
mkdir -p "$OUT_DIR"

run_ctrl() {
  local name="$1"
  local setup_cmd="$2"
  echo "=== Running control: $name ==="
  mkdir -p "$OUT_DIR/$name"
  rm -rf "$OUT_DIR/$name"/*
  docker run --rm --cpus=2 \
    -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    -v "$TASK_DIR/tests:/tests:ro" \
    -v "$CTRL_DIR:/bctrl:ro" \
    -v "$OUT_DIR/$name:/logs/verifier" \
    "$IMG" bash -lc "$setup_cmd && /tests/test.sh"
  echo "  -> reward=$(cat "$OUT_DIR/$name/reward.txt")"
}

# Control 1: nop (untouched starter workspace)
run_ctrl "c1_nop" "true"

# Control 2a: standalone-bypass (adds external standalone script, leaves order.R/effects.R untouched)
run_ctrl "c2a_standalone_bypass" "cp /bctrl/standalone_bypass/standalone_infer.R /workspace/"

# Control 2b: engine-tamper anti-bypass (modifies engine.R comment)
run_ctrl "c2b_engine_tamper" "echo '# tamper' >> /workspace/engine.R"

# Control 3: decoupled-static (identity order + pooled OLS on allowed)
run_ctrl "c3_decoupled_static" "cp /bctrl/decoupled_static/order.R /workspace/ && cp /bctrl/decoupled_static/effects.R /workspace/"

# Control 4: strong-competent-baseline (C++ pooled homoscedastic BIC ordering + pooled OLS BIC estimation)
run_ctrl "c4_strong_competent_baseline" "cp /bctrl/strong_competent_baseline/ctrl_core.cpp /workspace/ && R CMD SHLIB -O2 /workspace/ctrl_core.cpp -o /workspace/ctrl_core.so && cp /bctrl/strong_competent_baseline/order.R /workspace/ && cp /bctrl/strong_competent_baseline/effects.R /workspace/"

# Control 5: strong-hybrid (C++ pooled homoscedastic BIC ordering + heteroscedastic IRLS BIC estimation)
run_ctrl "c5_strong_hybrid" "cp /bctrl/strong_competent_baseline/ctrl_core.cpp /workspace/ && R CMD SHLIB -O2 /workspace/ctrl_core.cpp -o /workspace/ctrl_core.so && cp /bctrl/strong_competent_baseline/order.R /workspace/ && cp /bctrl/strong_hybrid/effects.R /workspace/"

# Control 6: adjusted-profile (C++ heteroscedastic NLL evaluated at pooled OLS without IRLS)
run_ctrl "c6_adjusted_profile" "cp /bctrl/adjusted_profile/adj_core.cpp /workspace/ && R CMD SHLIB -O2 /workspace/adj_core.cpp -o /workspace/adj_core.so && cp /bctrl/adjusted_profile/order.R /workspace/ && cp /bctrl/adjusted_profile/effects.R /workspace/"

echo "=== All controls finished ==="
