#include "fp4soc/gemm.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "fp4soc/fp4.hpp"
#include "fp4soc/precision.hpp"

namespace fp4soc {
namespace {

std::size_t checked_product(std::size_t a, std::size_t b) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
    throw std::length_error("matrix dimensions overflow");
  }
  return a * b;
}

struct Nvfp4Operand {
  explicit Nvfp4Operand(const Nvfp4Matrix& source)
      : matrix(source),
        blocks(source.k / kNvfp4Block + (source.k % kNvfp4Block != 0)) {
    const auto count = checked_product(source.rows, blocks);
    if (source.packed.size() != checked_product(count, kNvfp4Block / 2) ||
        source.block_scales.size() != count) {
      throw std::invalid_argument(
          "NVFP4 operand buffer size does not match shape");
    }
    if (!std::isfinite(source.global_scale) || source.global_scale <= 0.0F) {
      throw std::invalid_argument(
          "NVFP4 global scale must be finite and positive");
    }
    scales.reserve(count);
    for (auto code : source.block_scales) {
      const float scale = decode_e4m3(code);
      if (!std::isfinite(scale) || std::signbit(scale)) {
        throw std::invalid_argument(
            "NVFP4 block scale must have a clear sign bit and be finite");
      }
      const float effective = scale * source.global_scale;
      if (!std::isfinite(effective)) {
        throw std::invalid_argument(
            "NVFP4 effective block scale must be finite");
      }
      scales.push_back(effective);
    }
  }

  float operator()(std::size_t row, std::size_t k) const {
    const std::size_t block = row * blocks + k / kNvfp4Block;
    const std::size_t lane = k % kNvfp4Block;
    const auto byte = matrix.packed[block * (kNvfp4Block / 2) + lane / 2];
    return decode_fp4(static_cast<std::uint8_t>(byte >> (4 * (lane % 2)))) *
           scales[block];
  }

  const Nvfp4Matrix& matrix;
  std::size_t blocks;
  std::vector<float> scales;
};

template <typename Left, typename Right>
std::vector<std::uint16_t> tiled_gemm(std::size_t m, std::size_t n,
                                      std::size_t k, GemmTile tile,
                                      const Left& a, const Right& b) {
  if (tile.m == 0 || tile.n == 0 || tile.k == 0) {
    throw std::invalid_argument("GEMM tile extents must be positive");
  }
  std::vector<std::uint16_t> result(checked_product(m, n), 0);
  if (result.empty() || k == 0) {
    return result;
  }
  std::vector<float> accum(
      checked_product(std::min(m, tile.m), std::min(n, tile.n)));
  for (std::size_t i = 0, im; i < m; i += im) {
    im = std::min(tile.m, m - i);
    for (std::size_t j = 0, jn; j < n; j += jn) {
      jn = std::min(tile.n, n - j);
      std::fill_n(accum.begin(), im * jn, 0.0F);
      for (std::size_t p = 0, pk; p < k; p += pk) {
        pk = std::min(tile.k, k - p);
        for (std::size_t r = 0; r < im; ++r) {
          for (std::size_t c = 0; c < jn; ++c) {
            float& sum = accum[r * jn + c];
            for (std::size_t q = p; q < p + pk; ++q) {
              sum += a(i + r, q) * b(j + c, q);
            }
          }
        }
      }
      for (std::size_t r = 0; r < im; ++r) {
        for (std::size_t c = 0; c < jn; ++c) {
          result[(i + r) * n + j + c] = encode_bf16(accum[r * jn + c]);
        }
      }
    }
  }
  return result;
}

}  // namespace

std::vector<std::uint16_t> nvfp4_gemm(const Nvfp4Matrix& a,
                                      const Nvfp4Matrix& b, GemmTile tile) {
  if (a.k != b.k) {
    throw std::invalid_argument("NVFP4 reduction dimensions differ");
  }
  return tiled_gemm(a.rows, b.rows, a.k, tile, Nvfp4Operand(a),
                    Nvfp4Operand(b));
}

std::vector<std::uint16_t> bf16_gemm(const std::vector<std::uint16_t>& a,
                                     const std::vector<std::uint16_t>& b,
                                     std::size_t m, std::size_t n,
                                     std::size_t k, GemmTile tile) {
  if (a.size() != checked_product(m, k) || b.size() != checked_product(n, k)) {
    throw std::invalid_argument(
        "BF16 operand buffer size does not match shape");
  }
  return tiled_gemm(
      m, n, k, tile,
      [&](std::size_t row, std::size_t col) {
        return decode_bf16(a[row * k + col]);
      },
      [&](std::size_t row, std::size_t col) {
        return decode_bf16(b[row * k + col]);
      });
}

}  // namespace fp4soc
