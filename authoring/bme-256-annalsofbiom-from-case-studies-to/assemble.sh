#!/bin/bash
set -eu
cd "$(dirname "$0")"
t=../../tasks/$(basename "$PWD")
c=a-controls
cat > "$t/solution/solve.sh" <<'HEADER'
#!/bin/bash
set -eu
cd /workspace
sed -i '/^def reconstruct/,$d; /^# Joint reconstruction/,$d' utils_registered.py
cat >> utils_registered.py <<'PY'
# Joint reconstruction
HEADER
cat robust.py ref.py >> "$t/solution/solve.sh"
echo PY >> "$t/solution/solve.sh"
chmod +x "$t/solution/solve.sh"
sed '/^def reconstruct/,$d' "$t/environment/utils_registered.py" > "$c/strong_competent_baseline.py"
cat robust.py classic.py >> "$c/strong_competent_baseline.py"
sed -n '/^def project/,$p' ref.py >> "$c/strong_competent_baseline.py"
