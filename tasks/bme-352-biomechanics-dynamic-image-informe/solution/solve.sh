#!/bin/bash
set -eu
cd /workspace
cp "$(dirname "$(realpath "$0")")/inverse.py" .
cp "$(dirname "$(realpath "$0")")/transport.py" .
sed -i '/^        raise NotImplementedError/c\        from transport import advance\n        return advance(self, u_old, state, log_D, log_G, dt)' mech_hyper.py
sed -i '/^        raise NotImplementedError/c\        from inverse import invert\n        return invert(self.scans)' td_mechHyp.py
