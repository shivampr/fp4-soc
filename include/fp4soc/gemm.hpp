#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace fp4soc {

inline constexpr std::size_t kNvfp4Block = 16;

// Each row has ceil(k/16) complete blocks, with 8 packed bytes and one
// E4M3 scale per block. Logical K excludes the final block's padding.
struct Nvfp4Matrix {
  std::size_t rows;
  std::size_t k;
  std::vector<std::uint8_t> packed;
  std::vector<std::uint8_t> block_scales;
  float global_scale = 1.0F;  // Multiplicative dequantization scale.
};

struct GemmTile {
  std::size_t m = 16;
  std::size_t n = 16;
  std::size_t k = 32;
};

// Both inputs are stored as rows along K. Computes A * B^T, returns
// row-major M x N BF16 bit patterns, with no bias or existing C operand.
std::vector<std::uint16_t> nvfp4_gemm(const Nvfp4Matrix& a,
                                      const Nvfp4Matrix& b, GemmTile tile = {});

std::vector<std::uint16_t> bf16_gemm(const std::vector<std::uint16_t>& a,
                                     const std::vector<std::uint16_t>& b,
                                     std::size_t m, std::size_t n,
                                     std::size_t k, GemmTile tile = {});

}  // namespace fp4soc
