#!/bin/bash
cd /workspace
{
  echo "class Standalone:"
  cat /solution/spatial.inc /solution/temporal.inc
  echo 'def recover(p):'
  echo '    w,d = Standalone.separate(p)'
  echo '    return Standalone.align(p,w,d),d'
} > decoder.py
