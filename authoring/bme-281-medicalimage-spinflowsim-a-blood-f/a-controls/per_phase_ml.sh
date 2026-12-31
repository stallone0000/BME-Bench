#!/bin/bash
set -eu
sed -i '/    # BEGIN EXTENSION/,$d' syn.py
cat "${0%.sh}.inc" >> syn.py
