#include <iostream>

#include "tensors.h"


int main() {
    DataTensor<int, 1, 1> tensor;
    std::cout << tensor.get(0,0) << std::endl;
}