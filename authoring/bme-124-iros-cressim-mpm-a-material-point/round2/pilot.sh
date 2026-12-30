set -e
/solution/solve.sh
sed -i '/weight\[i\]=1\/(1+z);/a\                if(scale<2){switch(atoi(getenv("V"))){case 0: weight[i]=1/(1+z*z); break;case 1: weight[i]=1/(1+z*z/2);break;case 2:weight[i]=1/(1+z*.6);break;case 3:weight[i]=1/(1+z*1.4);break;case 4:weight[i]=1/(1+exp(std::min(50.,(err[i]-width*6)*.5)));break;case 5:weight[i]=1/(1+z*sqrt(z));break;}}' identify.cpp
./build.sh
python3 /study/pilot.py /tmp
