/solution/solve.sh
sed -i '/^def smooth/,$d' telemetry.py
cat "$(dirname "$0")/decoder.py" >> telemetry.py
