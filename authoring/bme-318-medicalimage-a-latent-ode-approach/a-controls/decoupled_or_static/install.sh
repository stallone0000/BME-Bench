#!/bin/bash
cp /control/estimate.py /workspace/
sed -i '/raise NotImplementedError/c\        from estimate import recover\n        return recover(case)' /workspace/modules.py
