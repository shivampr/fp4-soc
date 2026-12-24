#include <exception>
#include <iostream>
#include <stdexcept>

#include "fp4soc/gemm.hpp"

namespace {

// Test-only text protocol. Each operand supplies a global scale followed by
// counted packed bytes and counted scale bytes, all in decimal.
std::vector<std::uint8_t> read_bytes() {
  std::size_t count;
  if (!(std::cin >> count)) {
    throw std::runtime_error("missing byte count");
  }
  std::vector<std::uint8_t> bytes(count);
  for (auto& byte : bytes) {
    unsigned value;
    if (!(std::cin >> value) || value > 255) {
      throw std::runtime_error("invalid byte");
    }
    byte = static_cast<std::uint8_t>(value);
  }
  return bytes;
}

fp4soc::Nvfp4Matrix read_operand(std::size_t rows, std::size_t k) {
  float global_scale;
  if (!(std::cin >> global_scale)) {
    throw std::runtime_error("missing global scale");
  }
  return {rows, k, read_bytes(), read_bytes(), global_scale};
}

}  // namespace

int main() {
  try {
    std::size_t m, n, k;
    fp4soc::GemmTile tile;
    if (!(std::cin >> m >> n >> k >> tile.m >> tile.n >> tile.k)) {
      throw std::runtime_error("missing shape or tile");
    }
    const auto a = read_operand(m, k);
    const auto b = read_operand(n, k);
    for (auto value : fp4soc::nvfp4_gemm(a, b, tile)) {
      std::cout << value << '\n';
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
