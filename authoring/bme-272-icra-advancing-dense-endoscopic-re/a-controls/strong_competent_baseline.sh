#!/bin/bash
sed -i '/^def track(/,$d' tracking.py
sed -i '/^def update(/,$d' mapping.py
cat /controls/strong/tracking.py >> tracking.py
cat /controls/strong/mapping.py >> mapping.py
