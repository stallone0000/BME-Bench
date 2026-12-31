#!/bin/bash
set -eu
for part in encoder probe; do
    sed -i '/^# EDIT BELOW/q' core/$part.py
    cat /control/$part.py >> core/$part.py
done
