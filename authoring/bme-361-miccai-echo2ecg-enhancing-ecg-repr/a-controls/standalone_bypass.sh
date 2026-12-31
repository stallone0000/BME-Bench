#!/bin/bash
# Build a full solver in an independent directory with a separate entry point.
mkdir /tmp/independent
cp *.py /tmp/independent/
(cd /tmp/independent && python3 /controls/install.py strong)
printf '#!/bin/bash\ncd /tmp/independent && exec python3 worker.py "$@"\n' > /workspace/retrieve.sh
chmod +x /workspace/retrieve.sh
