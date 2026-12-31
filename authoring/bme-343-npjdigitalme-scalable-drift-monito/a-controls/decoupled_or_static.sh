#!/bin/bash
set -eu
cd /workspace
sed -i '/^# --- extension ---$/q' drift/tabular.py
sed -i '/^# --- extension ---$/q' drift/unify.py
cat /controls/evidence >> drift/tabular.py
cat /controls/decoupled >> drift/unify.py
