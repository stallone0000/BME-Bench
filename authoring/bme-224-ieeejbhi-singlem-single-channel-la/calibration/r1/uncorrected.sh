#!/bin/bash
source /controls/integrate.sh
sed -n '/^        from scipy.fft import dct, idct/,$p' /solution/codec >> adapter.py
