#pragma once

#include <istream>
#include <stdexcept>

#include "fp4soc/gemm.hpp"

namespace fp4soc::probe {

struct Input {
  std::size_t m, n, k;
  GemmTile tile;
  Nvfp4Matrix a, b;
};

inline std::vector<std::uint8_t> read_bytes(std::istream& input) {
  std::size_t count;
  if (!(input >> count)) throw std::runtime_error("missing byte count");
  std::vector<std::uint8_t> bytes(count);
  for (auto& byte : bytes) {
    unsigned value;
    if (!(input >> value) || value > 255)
      throw std::runtime_error("invalid byte");
    byte = static_cast<std::uint8_t>(value);
  }
  return bytes;
}

inline Nvfp4Matrix read_operand(std::istream& input, std::size_t rows,
                                std::size_t k) {
  float scale;
  if (!(input >> scale)) throw std::runtime_error("missing global scale");
  return {rows, k, read_bytes(input), read_bytes(input), scale};
}

inline Input read(std::istream& input) {
  Input result{};
  if (!(input >> result.m >> result.n >> result.k >> result.tile.m >>
        result.tile.n >> result.tile.k)) {
    throw std::runtime_error("missing shape or tile");
  }
  result.a = read_operand(input, result.m, result.k);
  result.b = read_operand(input, result.n, result.k);
  return result;
}

}  // namespace fp4soc::probe
