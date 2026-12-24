#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace fp4soc {

// NVFP4's E2M1 finite values, represented by a four-bit storage nibble.
enum class RoundingMode { NearestTiesToEven };

float decode_fp4(std::uint8_t nibble);

// NaN is rejected. Infinity and finite values outside the representable
// interval saturate. The sign of -0.0 is retained as the signed-zero nibble.
std::uint8_t encode_fp4(float value,
                        RoundingMode mode = RoundingMode::NearestTiesToEven);

std::vector<std::uint8_t> pack_nibbles(const std::vector<std::uint8_t>& nibbles);

std::vector<std::uint8_t> unpack_nibbles(const std::vector<std::uint8_t>& packed,
                                         std::size_t value_count);

}  // namespace fp4soc
