#!/bin/bash
sed -i '/^def track(/,$d' tracking.py
sed -i '/^def update(/,$d' mapping.py
cat /controls/planar/tracking.py >> tracking.py
cat /controls/planar/mapping.py >> mapping.py
