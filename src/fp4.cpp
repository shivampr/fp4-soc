#include "fp4soc/fp4.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace fp4soc {
namespace {

constexpr std::array<float, 8> kMagnitudeValues{0.0F, 0.5F, 1.0F, 1.5F,
                                                2.0F, 3.0F, 4.0F, 6.0F};

}  // namespace

float decode_fp4(const std::uint8_t nibble) {
  const std::uint8_t code = nibble & 0x0FU;
  const bool negative = (code & 0x08U) != 0;
  const float magnitude = kMagnitudeValues[code & 0x07U];
  return negative ? -magnitude : magnitude;
}

std::uint8_t encode_fp4(const float value, const RoundingMode mode) {
  if (mode != RoundingMode::NearestTiesToEven) {
    throw std::invalid_argument("unsupported FP4 rounding mode");
  }
  if (std::isnan(value)) {
    throw std::invalid_argument("FP4 has no NaN encoding");
  }

  const bool negative = std::signbit(value);
  const float magnitude = std::fabs(value);
  std::size_t selected = kMagnitudeValues.size() - 1;
  if (magnitude < kMagnitudeValues.back()) {
    for (std::size_t i = 0; i + 1 < kMagnitudeValues.size(); ++i) {
      const float lower = kMagnitudeValues[i];
      const float upper = kMagnitudeValues[i + 1];
      const float midpoint = (lower + upper) / 2.0F;
      if (magnitude < midpoint) {
        selected = i;
        break;
      }
      if (magnitude == midpoint) {
        // The magnitude codes are ordered and even codes are the ties-to-even
        // choices. This also makes 0.25 round to +0 and -0 respectively.
        selected = (i % 2U == 0U) ? i : i + 1U;
        break;
      }
    }
  }

  const std::uint8_t sign = negative ? 0x08U : 0x00U;
  return static_cast<std::uint8_t>(sign | selected);
}

std::vector<std::uint8_t> pack_nibbles(const std::vector<std::uint8_t>& nibbles) {
  std::vector<std::uint8_t> packed((nibbles.size() + 1U) / 2U, 0U);
  for (std::size_t i = 0; i < nibbles.size(); ++i) {
    if ((nibbles[i] & 0xF0U) != 0U) {
      throw std::invalid_argument("FP4 nibble contains bits outside the low nibble");
    }
    if ((i & 1U) == 0U) {
      packed[i / 2U] |= nibbles[i];
    } else {
      packed[i / 2U] |= static_cast<std::uint8_t>(nibbles[i] << 4U);
    }
  }
  return packed;
}

std::vector<std::uint8_t> unpack_nibbles(const std::vector<std::uint8_t>& packed,
                                         const std::size_t value_count) {
  if (value_count > packed.size() * 2U) {
    throw std::invalid_argument("packed buffer is too short for requested values");
  }
  std::vector<std::uint8_t> nibbles(value_count, 0U);
  for (std::size_t i = 0; i < value_count; ++i) {
    nibbles[i] = ((i & 1U) == 0U) ? (packed[i / 2U] & 0x0FU)
                                  : static_cast<std::uint8_t>(packed[i / 2U] >> 4U);
  }
  return nibbles;
}

}  // namespace fp4soc
