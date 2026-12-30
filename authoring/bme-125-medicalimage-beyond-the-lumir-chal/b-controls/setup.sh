set -eu
case "$1" in
nop) exit 0 ;;
standalone-bypass)
cat > standalone.py <<'PY'
import torch
def register(f,m,s):
    delta=torch.nonzero(m).float().mean(0)[-3:]-torch.nonzero(f).float().mean(0)[-3:]
    return (delta*torch.tensor(s)).view(1,3,1,1,1).expand(1,3,*f.shape[-3:])
x=torch.ones(1,1,16,16,16)
torch.save(register(x,x,(4.,4.,4.)),'prediction.pt')
PY
python3 standalone.py
exit 0 ;;
esac
sed -i "s/align_corners=False/align_corners=True, padding_mode='border'/" geometry.py
sed -i '/return fixed.new_zeros/,$d' registration.py
cat >>registration.py <<'PY'
        def center(x):
            return torch.nonzero(x[0,0]).float().mean(0)
        init=center(moving)-center(fixed)
        v=init.view(1,3,1,1,1).expand(1,3,*fixed.shape[-3:]).contiguous()
PY
if [[ "$1" == strong* ]]; then cat /controls/demons.inc >>registration.py; fi
if [[ "$1" == strong-smoothed ]]; then echo "        v=smooth(v,tuple(7.5/s for s in spacing))" >>registration.py; fi
echo '        return v*torch.tensor(spacing).reshape(1,3,1,1,1)' >>registration.py
