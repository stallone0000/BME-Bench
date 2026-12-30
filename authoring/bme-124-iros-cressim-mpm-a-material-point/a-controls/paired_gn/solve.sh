#!/bin/sh
set -eu
here=$(dirname "$0")
cp "$here"/*.h /workspace/core/
cp "$here"/identify.cpp /workspace/
