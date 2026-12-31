#include "poly_utils.h"
#include <iostream>
int main(int argc,char **argv) {
    if(argc!=2) return 1;
    int n=std::stoi(argv[1]);
    std::vector<double> blocks(n*n*16);
    sheet::fill_injection_matrix(n,blocks.data());
    std::cout.write(reinterpret_cast<char*>(blocks.data()),blocks.size()*sizeof(double));
}
