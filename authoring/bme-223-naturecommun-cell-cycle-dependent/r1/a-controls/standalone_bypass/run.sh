#!/bin/bash
set -eu
cd /controls/r0_winner
{ echo '#define infer first_only'; cat ../standalone_bypass/prior.cpp; echo '#undef infer'; cat expand.inc; } >/workspace/genome.cpp
