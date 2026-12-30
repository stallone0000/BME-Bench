set -eu
cd "$(dirname "$0")"
task=../../../tasks/bme-137-miccai-hemopic-a-physics-informed
sed '/^def recover_input/,$d' "$task/environment/core/preprocessing.py" > repair-probe/preprocessing.py
cat "$task/solution/input.py" >> repair-probe/preprocessing.py
sed '/^def fit_scan/,$d' "$task/environment/core/roi_fit.py" > repair-probe/roi_fit.py
sed -e 's/g = 1+(ratio-1)\*E/g = np.maximum(.02,1+(ratio-1)*E)/' -e '/return np.stack(\[f,m\*f\/60/s/$/.clip([3,.18,2,.25,0,0,0],[140,13,40,2.5,7,1,.4])/' "$task/solution/fit.py" >> repair-probe/roi_fit.py
bash run.sh repair-probe
