#!/bin/bash
set -eu
mkdir -p /logs/verifier
timeout -k 10 540 python3 /check/stress.py "$1"
