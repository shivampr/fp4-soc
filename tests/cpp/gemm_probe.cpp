#include <exception>
#include <iostream>

#include "gemm_protocol.hpp"

int main(int argc, char**) {
  try {
    if (argc != 1) throw std::invalid_argument("usage: fp4_gemm_probe");
    const auto input = fp4soc::probe::read(std::cin);
    for (auto value : fp4soc::nvfp4_gemm(input.a, input.b, input.tile)) {
      std::cout << value << '\n';
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
