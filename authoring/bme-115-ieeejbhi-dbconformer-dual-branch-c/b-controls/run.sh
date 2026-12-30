set -eu
cd "$(dirname "$0")"
task=../../../tasks/bme-115-ieeejbhi-dbconformer-dual-branch-c
for kind in ${*:-strong static standalone-bypass malformed}; do
    w="$PWD/$kind"
    mkdir -p "$w/logs"
    cp "$task/environment/"{blocks.py,calibration.bin} "$w/"
    sed 's/return x_fused, out/return x_temporal, attn_weights.view(1,20), out/' "$task/environment/decoder.py" >"$w/decoder.py"
    sed '/^def recover/,$d' "$task/environment/alignment.py" >"$w/alignment.py"
    echo "KIND='$kind'" >> "$w/alignment.py"
    cat control.py >> "$w/alignment.py"
    if test "$kind" = malformed; then
        echo "KIND = 'static'
old = Stream.step
def corrupt(self, packet):
    x, g, z = old(self, packet)
    z[0,0] = np.nan
    return x,g,z
Stream.step = corrupt" >> "$w/alignment.py"
    fi
    if test "$kind" = standalone-bypass; then
        cat >"$w/decoder.py" <<'PY'
import torch
class Monitor(torch.nn.Module):
    def load_calibration(self,path):
        return self.eval()
    def forward(self,x):
        return torch.zeros(1,8,40),torch.full((1,20),.05),torch.zeros(1,2)
PY
    fi
    docker run --rm --network none --cpus 2 --memory 4g -v "$w:/workspace:ro" -v "$w/logs:/logs/verifier" -v "$(realpath "$task/tests"):/tests:ro" bmebench-base-neuro-signal:arm64 /tests/test.sh
    head -7 "$w/logs/results.json"
done
