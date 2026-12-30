set -eu
cd /workspace
sed -i '/^        raise NotImplementedError/,$d' model.py adapter.py
cat >> model.py <<'PY'
        return torch.stack([self(x[:,s:s+416].unfold(1,128,96).contiguous()*.01)[0]
                            for s in (0,48)],1)
PY
