set -e
/solution/solve.sh
sed -i 's@weight\[i\]=1/(1+z);@double tail=atof(getenv("V")); weight[i]=1/(1+z+tail*z*z);@' identify.cpp
./build.sh
python3 /study/refine.py /tmp
