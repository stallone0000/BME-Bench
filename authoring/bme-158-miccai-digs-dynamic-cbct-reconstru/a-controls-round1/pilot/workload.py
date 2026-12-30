from dataclasses import replace
REGIME_SPECS = [replace(REGIME_SPECS[i-1],seed=100+i+offset) for i,offset in [(5,87239),(1,0),(5,0),(10,0),(12,0),(2,87239)]]
